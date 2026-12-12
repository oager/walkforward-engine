"""Paired run-vs-run comparison (wfa/compare.py, scripts/compare_runs.py)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

from known_edge_adapter import KnownEdgeAdapter  # noqa: E402

from wfa.compare import OOS_TRADES_FILE, compare_runs, paired_test  # noqa: E402


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TwoSymbolAdapter(KnownEdgeAdapter):
    """Alternates trades between two symbols."""
    def run(self, params, start, end):
        t = super().run(params, start, end)
        return t.assign(symbol=np.where(t["trade_id"] % 2 == 0, "AAA", "BBB"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, Path]:
    """WFA runs written by scripts/run_wfa.py --out, built once for the module."""
    mp = pytest.MonkeyPatch()
    out: dict[str, Path] = {}
    specs = {
        "null0": (KnownEdgeAdapter(edge=0.0, seed=0), []),
        "null0_again": (KnownEdgeAdapter(edge=0.0, seed=0), []),
        "null1": (KnownEdgeAdapter(edge=0.0, seed=1), []),
        "edge0": (KnownEdgeAdapter(edge=0.3, seed=0), []),
        "null0_seed7": (KnownEdgeAdapter(edge=0.0, seed=0), ["--seed", "7"]),
        "sym_null": (TwoSymbolAdapter(edge=0.0, seed=0), []),
        "sym_edge": (TwoSymbolAdapter(edge=0.3, seed=0), []),
    }
    try:
        for name, (adapter, extra) in specs.items():
            mod = _load_script("run_wfa")
            mp.setattr(mod, "load_adapter", lambda bot, a=adapter: a)
            d = tmp_path_factory.mktemp(name)
            mp.setattr(sys, "argv", ["run_wfa.py", "--bot", "x", "--search", "grid",
                                     "--baselines", "none", "--out", str(d), *extra])
            try:
                mod.main()
            except SystemExit as e:
                assert not e.code, f"run {name} exited {e.code}"
            out[name] = d
    finally:
        mp.undo()
    return out


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


# ── run_wfa.py writes the trades ──────────────────────────────────────────────

def test_run_writes_oos_trades_tagged_by_fold(runs) -> None:
    trades = pd.read_csv(runs["null0"] / OOS_TRADES_FILE)
    result = json.loads((runs["null0"] / "wfa_result.json").read_text())
    assert {"fold", "pnl", "entry_time"} <= set(trades.columns)
    per_fold = trades.groupby("fold").size().to_dict()
    assert per_fold == {f["fold"]: f["oos_n_trades"] for f in result["folds"]}


# ── the comparison ────────────────────────────────────────────────────────────

def test_planted_edge_run_is_ahead_beyond_noise(runs) -> None:
    r = compare_runs(runs["null0"], runs["edge0"])
    assert r["comparable"] and r["same_setup"]          # the edge is a constructor arg: unseen by the stamp
    p = r["pooled"]
    assert p["n_folds"] == r["n_matched_folds"] == 20
    assert p["mean_diff_per_fold"] > 0 and p["b_ahead"] >= 15
    assert p["p_two_sided"] <= 0.05 and p["min_possible_p"] < 0.05


def test_identical_runs_show_no_difference(runs) -> None:
    p = compare_runs(runs["null0"], runs["null0_again"])["pooled"]
    assert p["mean_diff_per_fold"] == 0.0 and p["ties"] == p["n_folds"]
    assert p["p_two_sided"] == 1.0


def test_noise_vs_noise_is_not_significant(runs) -> None:
    assert compare_runs(runs["null0"], runs["null1"])["pooled"]["p_two_sided"] > 0.05


def test_direction_is_two_sided(runs) -> None:
    fwd = compare_runs(runs["null0"], runs["edge0"])["pooled"]
    rev = compare_runs(runs["edge0"], runs["null0"])["pooled"]
    assert rev["mean_diff_per_fold"] == pytest.approx(-fwd["mean_diff_per_fold"])
    assert rev["p_two_sided"] == pytest.approx(fwd["p_two_sided"])


def test_setup_diff_names_the_changed_argument(runs) -> None:
    r = compare_runs(runs["null0"], runs["null0_seed7"])
    assert not r["same_setup"] and r["comparable"]
    assert any(d.startswith("params.seed: A=42 B=7") for d in r["setup_diff"])


def test_changed_data_is_not_comparable(runs, tmp_path) -> None:
    b = _copy(runs["edge0"], tmp_path / "b")
    m = json.loads((b / "manifest.json").read_text())
    m["stamp"]["data"]["path"] = "/somewhere/else.parquet"
    (b / "manifest.json").write_text(json.dumps(m))
    r = compare_runs(runs["null0"], b)
    assert not r["comparable"] and "data differs" in r["not_comparable_reasons"][0]
    assert r["pooled"] is not None                       # still computed, just flagged
    assert compare_runs(runs["null0"], b, allow_data_change=True)["comparable"]


def test_failed_fold_is_dropped_from_matching(runs, tmp_path) -> None:
    b = _copy(runs["edge0"], tmp_path / "b")
    res = json.loads((b / "wfa_result.json").read_text())
    res["folds"][3]["oos_error"] = "RuntimeError: boom"
    (b / "wfa_result.json").write_text(json.dumps(res))
    r = compare_runs(runs["null0"], b)
    assert (r["n_folds_b"], r["n_matched_folds"]) == (19, 19)


def test_no_shared_window_is_not_comparable(runs, tmp_path) -> None:
    b = _copy(runs["edge0"], tmp_path / "b")
    res = json.loads((b / "wfa_result.json").read_text())
    for f in res["folds"]:
        f["test_start"] = "1999-01-01"
    (b / "wfa_result.json").write_text(json.dumps(res))
    r = compare_runs(runs["null0"], b)
    assert not r["comparable"] and r["pooled"] is None


def test_missing_trades_file_fails_loud(runs, tmp_path) -> None:
    b = _copy(runs["edge0"], tmp_path / "b")
    (b / OOS_TRADES_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=OOS_TRADES_FILE):
        compare_runs(runs["null0"], b)


def test_per_symbol_then_pooled(runs) -> None:
    r = compare_runs(runs["sym_null"], runs["sym_edge"])
    assert set(r["per_symbol"]) == {"AAA", "BBB"}
    total = sum(t["total_diff"] for t in r["per_symbol"].values())
    assert total == pytest.approx(r["pooled"]["total_diff"])


def test_few_folds_report_their_floor() -> None:
    t = paired_test(np.ones(4), test_months=3, n_null=500)
    assert t["block_len"] == 2 and t["min_possible_p"] == 0.5


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli(monkeypatch, *args) -> int:
    mod = _load_script("compare_runs")
    monkeypatch.setattr(sys, "argv", ["compare_runs.py", *map(str, args)])
    try:
        mod.main()
    except SystemExit as e:
        return e.code
    return 0


def test_cli_exit_codes_and_verdict(runs, tmp_path, monkeypatch, capsys) -> None:
    code = _cli(monkeypatch, runs["null0"], runs["edge0"], "--n-null", 2000,
                "--json", tmp_path / "r.json")
    out = capsys.readouterr().out
    assert code == 0 and "Verdict: B AHEAD of A beyond noise" in out
    assert json.loads((tmp_path / "r.json").read_text())["comparable"] is True

    b = _copy(runs["edge0"], tmp_path / "b")
    m = json.loads((b / "manifest.json").read_text())
    m["stamp"]["data"]["path"] = "/elsewhere"
    (b / "manifest.json").write_text(json.dumps(m))
    assert _cli(monkeypatch, runs["null0"], b) == 2
    assert "NOT COMPARABLE" in capsys.readouterr().out

    (b / OOS_TRADES_FILE).unlink()
    assert _cli(monkeypatch, runs["null0"], b) == 1
