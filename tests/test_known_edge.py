"""Harness self-test: PLANTED and NULL (design §6).

Runs the whole pipeline — folds, grid search, stitching, survival gate — on
KnownEdgeAdapter, where the answer is known:

- PLANTED: one arm carries an edge of 0.15 sigma per trade. The engine must pick it
  in most folds and the survival gate must pass it in most seeds (its POWER).
- NULL: no arm has an edge. The gate must pass in at most 10% of seeds (its real
  FALSE-PASS RATE). A higher rate means folds + search + stitching + survival
  manufacture edges from noise, whatever the adapter.

Both run with Normal pnl and with Student-t df 3 (fat tails).

Measured on 2026-12-07 (20 PLANTED / 100 NULL seeds per tail type): PLANTED passed
18/20 normal, 17/20 t3, picking the planted arm in 85% / 82% of folds; NULL passed
2/100 normal, 3/100 t3. At 0.10 sigma, power falls to 13/20 normal, 9/20 t3. The
seeds below are fixed, so the test is deterministic; the bounds leave margin.

The sign-flip null p-value is off here: it is report-only by default (it cannot
change the verdict) and costs ~4 s per run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from known_edge_adapter import PLANTED_ARM, KnownEdgeAdapter  # noqa: E402

from wfa.runner import run_wfa  # noqa: E402
from wfa.survival import SurvivalThresholds, evaluate_wfa_result  # noqa: E402

GATE = SurvivalThresholds(run_null=False)
N_PLANTED_SEEDS = 8
N_NULL_SEEDS = 25
MAX_FALSE_PASS_RATE = 0.10


def _run(edge: float, tails: str, seed: int) -> tuple[bool, float]:
    """(survival passed, share of folds that picked the planted arm)."""
    result = run_wfa(KnownEdgeAdapter(edge=edge, tails=tails, seed=seed),
                     search_method="grid", baselines=(), seed=seed)
    assert result.folds, "self-test produced no folds"
    picked = sum(fr.best_params["arm"] == PLANTED_ARM for fr in result.folds) / len(result.folds)
    return bool(evaluate_wfa_result(result, thresholds=GATE).passed), picked


@pytest.mark.parametrize("tails", ["normal", "t3"])
def test_planted_edge_is_found_and_passes(tails: str) -> None:
    runs = [_run(0.15, tails, s) for s in range(N_PLANTED_SEEDS)]
    n_pass = sum(passed for passed, _ in runs)
    mean_picked = sum(picked for _, picked in runs) / len(runs)
    assert mean_picked >= 0.70, f"planted arm picked in only {mean_picked:.0%} of folds"
    assert n_pass >= 6, f"gate passed the planted edge in only {n_pass}/{N_PLANTED_SEEDS} seeds"


@pytest.mark.parametrize("tails", ["normal", "t3"])
def test_null_false_pass_rate_is_bounded(tails: str) -> None:
    n_pass = sum(_run(0.0, tails, s)[0] for s in range(N_NULL_SEEDS))
    assert n_pass / N_NULL_SEEDS <= MAX_FALSE_PASS_RATE, (
        f"gate passed pure noise in {n_pass}/{N_NULL_SEEDS} seeds "
        f"(> {MAX_FALSE_PASS_RATE:.0%}): the pipeline manufactures edges")


def test_adapter_is_consistent_across_windows() -> None:
    """The same day's trade is identical whichever window asks for it."""
    a = KnownEdgeAdapter(seed=3)
    start, mid, end = a.data_range()[0], a._entries[300], a._entries[600]
    whole = a.run({"arm": 1}, start, end)
    tail = a.run({"arm": 1}, mid, end)
    assert tail["pnl"].tolist() == whole["pnl"].iloc[300:].tolist()
    assert (tail["entry_time"] >= mid).all() and (tail["entry_time"] < end).all()
