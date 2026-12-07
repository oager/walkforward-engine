"""Paired comparison of two WFA runs: did the change between A and B help?

Comparing two runs' stitched Sortino by eye misleads three ways: the runs may differ in
more than the change under test, they may not cover the same OOS windows, and the gap
may be noise. This module answers each:

1. Setup: diff the two stamps (manifest.json) and list every difference. A different
   data snapshot confounds any comparison -> NOT COMPARABLE (unless allowed). No
   difference at all = the same setup twice (a change the stamp can't see, e.g. an
   adapter constructor argument, or run-to-run noise).
2. Matching: only OOS windows both runs completed (no oos_error) are compared.
3. Noise: per matched fold, d = pnl_B - pnl_A (dollars). Two-sided block sign-flip test
   on mean(d) (wfa/null_test.py's flip_signs; blocks keep neighbouring folds' correlation).
   With few folds the smallest reachable p is 2 / 2**n_blocks — reported, so a
   "not significant" that could never have been significant is visible.

Per symbol first when trades carry a `symbol` column with 2+ symbols; pooled after.
Reads <run>/wfa_result.json, <run>/manifest.json and <run>/oos_trades.csv (written by
scripts/run_wfa.py --out; runs from before 2026-12-07 lack the trades file).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from wfa.manifest import _diff
from wfa.null_test import default_block_len, flip_signs

OOS_TRADES_FILE = "oos_trades.csv"
CONFOUNDING_PREFIXES = ("data",)   # stamp sections that make a comparison meaningless


def load_run(run_dir) -> dict:
    d = Path(run_dir)
    missing = [f for f in ("wfa_result.json", "manifest.json", OOS_TRADES_FILE)
               if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{d}: missing {', '.join(missing)} — re-run scripts/run_wfa.py with --out "
            f"(runs from before {OOS_TRADES_FILE} was added cannot be compared)")
    return {
        "dir": str(d),
        "result": json.loads((d / "wfa_result.json").read_text()),
        "stamp": json.loads((d / "manifest.json").read_text()).get("stamp", {}),
        "trades": pd.read_csv(d / OOS_TRADES_FILE),
    }


def _completed_folds(result: dict) -> dict[tuple[str, str], int]:
    """OOS window (test_start, test_end) -> fold index, for folds whose OOS ran."""
    return {(f["test_start"], f["test_end"]): f["fold"]
            for f in result.get("folds", []) if not f.get("oos_error")}


def _fold_pnl(trades: pd.DataFrame, fold_ids: list[int], symbol=None) -> np.ndarray:
    t = trades if symbol is None else trades[trades["symbol"] == symbol]
    per_fold = t.groupby("fold")["pnl"].sum() if not t.empty else pd.Series(dtype=float)
    return np.array([float(per_fold.get(f, 0.0)) for f in fold_ids])


def paired_test(diff: np.ndarray, *, test_months: int, n_null: int = 10_000,
                block_len: int | None = None, seed: int = 42) -> dict:
    """Two-sided block sign-flip test of mean(diff) = 0."""
    n = len(diff)
    block = block_len or default_block_len(n)
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    hits = sum(abs(flip_signs(diff, block, rng).mean()) >= abs(observed) for _ in range(n_null))
    n_blocks = math.ceil(n / block)
    return {
        "n_folds": n,
        "mean_diff_per_fold": observed,
        "mean_diff_per_month": observed / test_months,
        "total_diff": float(diff.sum()),
        "b_ahead": int((diff > 0).sum()),
        "a_ahead": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "p_two_sided": (1 + hits) / (1 + n_null),
        "min_possible_p": min(1.0, 2 / 2 ** n_blocks),
        "block_len": block,
    }


def compare_runs(dir_a, dir_b, *, n_null: int = 10_000, block_len: int | None = None,
                 seed: int = 42, allow_data_change: bool = False) -> dict:
    a, b = load_run(dir_a), load_run(dir_b)
    setup = _diff(a["stamp"], b["stamp"], labels=("A", "B"))
    confounders = [s for s in setup if s.split(".", 1)[0].split(":", 1)[0] in CONFOUNDING_PREFIXES]
    folds_a, folds_b = _completed_folds(a["result"]), _completed_folds(b["result"])
    windows = sorted(set(folds_a) & set(folds_b))

    reasons = []
    if confounders and not allow_data_change:
        reasons.append("the data differs — any gap mixes the change with the data: "
                       + "; ".join(confounders[:3]))
    if not windows:
        reasons.append("no OOS window was completed by both runs")

    report = {
        "a": a["dir"], "b": b["dir"],
        "setup_diff": setup,
        "same_setup": not setup,
        "comparable": not reasons,
        "not_comparable_reasons": reasons,
        "n_folds_a": len(folds_a), "n_folds_b": len(folds_b),
        "n_matched_folds": len(windows),
        "per_symbol": {},
        "pooled": None,
    }
    if not windows:
        return report

    test_months = int(a["result"].get("test_months") or 1)
    ids_a = [folds_a[w] for w in windows]
    ids_b = [folds_b[w] for w in windows]
    kw = dict(test_months=test_months, n_null=n_null, block_len=block_len, seed=seed)

    if "symbol" in a["trades"].columns and "symbol" in b["trades"].columns:
        symbols = sorted(set(a["trades"]["symbol"]) | set(b["trades"]["symbol"]))
        if len(symbols) > 1:
            for sym in symbols:
                d = _fold_pnl(b["trades"], ids_b, sym) - _fold_pnl(a["trades"], ids_a, sym)
                report["per_symbol"][str(sym)] = paired_test(d, **kw)

    report["pooled"] = paired_test(_fold_pnl(b["trades"], ids_b) - _fold_pnl(a["trades"], ids_a), **kw)
    return report
