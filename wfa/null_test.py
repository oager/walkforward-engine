"""Sign-flip null for an OOS trade stream — design docs/design/2026-09-27-harness-integrity-controls.md §2.

Flips the sign of each trade's pnl, in blocks of consecutive trades. That destroys any
directional edge while keeping magnitude, skew, fat tails and trade count, so it:
  - gives a permutation p-value that assumes only symmetry under the null (PSR assumes
    the first four moments describe the returns — options, rare-event and small-n P&L
    are exactly where the two disagree), and
  - measures how often a given gate PASSES noise shaped like this strategy's P&L.

This is an EDGE test. montecarlo.py's "reshuffle" is a RISK test: it permutes trade
order and keeps the edge intact. Don't confuse the two.

Standalone: the statistic and the gate are passed in as callables, so this module
imports nothing from survival.py (which imports it).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NullResult:
    statistic: str
    observed: float | None
    p_value: float | None                 # (1 + #{null >= observed}) / (1 + n_null); None = not computable
    n_null: int
    block_len: int
    false_pass_rate: float | None = None  # share of null draws the gate PASSED; None = no gate
    n_gate: int = 0
    note: str = ""


def default_block_len(n: int) -> int:
    """Integer ceiling of the cube root of n, at least 1 (exact — no float round-off)."""
    c = max(1, round(n ** (1 / 3))) if n > 0 else 1
    while c ** 3 < n:
        c += 1
    while c > 1 and (c - 1) ** 3 >= n:
        c -= 1
    return c


def flip_signs(pnl: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """`pnl` with one random sign (+1/-1) per block of `block_len` consecutive trades."""
    n = len(pnl)
    n_blocks = -(-n // block_len)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n_blocks)
    return pnl * np.repeat(signs, block_len)[:n]


def sign_flip_null(
    trades: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    statistic_name: str = "custom",
    n_null: int = 2000,
    block_len: int | None = None,
    seed: int = 42,
    gate: Callable[[pd.DataFrame], object] | None = None,
    n_gate: int = 200,
) -> NullResult:
    """Block sign-flip null over `trades["pnl"]`.

    Trades are ordered by `exit_time` when present, so blocks are runs of consecutive
    trades. `statistic(df) -> float` is computed on the real trades and on every flipped
    copy; higher = better. `gate(df) -> truthy` (e.g. a survival verdict's `passed`) is
    evaluated on the first `n_gate` flipped copies to give its false-pass rate.
    Deterministic for a given `seed`.
    """
    if trades is None or trades.empty or "pnl" not in trades.columns:
        return NullResult(statistic_name, None, None, 0, 1, note="no usable trades")

    ordered = (trades.sort_values("exit_time", kind="stable") if "exit_time" in trades.columns
               else trades).reset_index(drop=True)
    pnl = ordered["pnl"].astype(float).to_numpy()
    block = block_len or default_block_len(len(pnl))

    observed = float(statistic(ordered))
    if not math.isfinite(observed):
        return NullResult(statistic_name, None, None, 0, block,
                          note=f"observed {statistic_name} not finite ({observed}) — no p-value")

    rng = np.random.default_rng(seed)
    work = ordered.copy()
    n_gate_run = n_gate if gate is not None else 0
    hits = gate_passes = 0
    for i in range(max(n_null, n_gate_run)):
        work["pnl"] = flip_signs(pnl, block, rng)
        if i < n_null and statistic(work) >= observed:   # -inf / NaN never count as >=
            hits += 1
        if i < n_gate_run and gate(work):
            gate_passes += 1

    p = (1 + hits) / (1 + n_null)
    fpr = gate_passes / n_gate_run if n_gate_run else None
    note = f"sign-flip {statistic_name}: observed={observed:.4g}, block={block}, n={n_null}"
    if fpr is not None:
        note += f"; gate passes {fpr:.1%} of {n_gate_run} null draws"
    return NullResult(statistic_name, observed, p, n_null, block,
                      false_pass_rate=fpr, n_gate=n_gate_run, note=note)
