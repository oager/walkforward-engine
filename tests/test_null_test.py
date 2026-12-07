"""Sign-flip null + gate false-pass rate — design docs/design/2026-09-27-harness-integrity-controls.md §2.

Flipping the sign of each OOS trade's pnl (in blocks) destroys any directional edge
while keeping the P&L's magnitude, skew, fat tails and trade count. That gives:
  - a permutation p-value that assumes only symmetry under the null (PSR assumes the
    first four moments describe the returns — options / rare-event / small-n P&L is
    exactly where the two disagree), and
  - the gate's empirical false-pass rate on noise shaped like THIS strategy's P&L.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from wfa.null_test import default_block_len, flip_signs, sign_flip_null
from wfa.survival import SurvivalThresholds, evaluate_survival, evaluate_wfa_result


def _total(d: pd.DataFrame) -> float:
    return float(d["pnl"].sum())


def _book(pnls) -> pd.DataFrame:
    return pd.DataFrame({"pnl": [float(x) for x in pnls]})


FAST = SurvivalThresholds(run_montecarlo=False, min_trades=10)


# ── block helpers ─────────────────────────────────────────────────────────────

def test_default_block_len_is_cube_root_and_at_least_one() -> None:
    assert default_block_len(0) == 1
    assert default_block_len(1) == 1
    assert default_block_len(8) == 2
    assert default_block_len(27) == 3
    assert default_block_len(28) == 4


def test_flip_keeps_magnitudes_and_one_sign_per_block() -> None:
    pnl = np.arange(1.0, 11.0)
    out = flip_signs(pnl, block_len=3, rng=np.random.default_rng(0))
    assert np.array_equal(np.abs(out), pnl)
    for s in range(0, 10, 3):
        signs = np.sign(out[s:s + 3])
        assert (signs == signs[0]).all()


# ── the p-value ───────────────────────────────────────────────────────────────

def test_planted_edge_gives_small_p() -> None:
    trades = _book(np.random.default_rng(1).normal(5.0, 1.0, 200))
    r = sign_flip_null(trades, _total, statistic_name="total_pnl", n_null=500, seed=7)
    assert r.p_value is not None and r.p_value < 0.01


def test_zero_edge_p_is_not_systematically_small() -> None:
    ps = []
    for s in range(30):
        trades = _book(np.random.default_rng(100 + s).normal(0.0, 1.0, 100))
        ps.append(sign_flip_null(trades, _total, n_null=300, seed=s).p_value)
    assert 0.3 <= float(np.mean(ps)) <= 0.7
    assert sum(p <= 0.05 for p in ps) / len(ps) <= 0.2


def test_p_is_bounded_and_deterministic_for_a_seed() -> None:
    trades = _book(np.random.default_rng(2).normal(1.0, 3.0, 80))
    a = sign_flip_null(trades, _total, n_null=400, seed=11)
    b = sign_flip_null(trades, _total, n_null=400, seed=11)
    assert a.p_value == b.p_value
    assert 1 / (400 + 1) <= a.p_value <= 1.0


def test_non_finite_observed_statistic_gives_no_p() -> None:
    r = sign_flip_null(_book([1, -1, 2]), lambda d: float("-inf"), n_null=50)
    assert r.p_value is None
    assert "not finite" in r.note


def test_no_usable_trades_gives_no_p() -> None:
    assert sign_flip_null(_book([]), _total, n_null=50).p_value is None
    assert sign_flip_null(pd.DataFrame({"x": [1, 2]}), _total, n_null=50).p_value is None


# ── the gate's false-pass rate ────────────────────────────────────────────────

def test_gate_false_pass_rate_on_symmetric_noise_is_about_half() -> None:
    trades = _book(np.random.default_rng(3).normal(0.0, 1.0, 100))
    r = sign_flip_null(trades, _total, n_null=100, gate=lambda d: _total(d) > 0,
                       n_gate=200, seed=5)
    assert r.false_pass_rate is not None
    assert 0.3 <= r.false_pass_rate <= 0.7
    assert r.n_gate == 200


# ── survival integration ──────────────────────────────────────────────────────

def test_survival_reports_null_p_without_changing_the_verdict() -> None:
    trades = _book(np.random.default_rng(4).normal(20.0, 10.0, 60))
    t = SurvivalThresholds(run_montecarlo=False, min_trades=10, null_gate_n=50)
    with_null = evaluate_survival(trades, thresholds=t)
    off = evaluate_survival(trades, thresholds=SurvivalThresholds(run_montecarlo=False,
                                                                  min_trades=10, run_null=False))
    f = next(x for x in with_null.filters if x.name == "null_p")
    assert f.passed is None                     # report only by default
    assert f.value is not None and f.value < 0.05
    assert with_null.passed == off.passed
    assert with_null.null_p == f.value
    assert with_null.null_false_pass_rate is not None


def test_gate_false_pass_rate_is_opt_in_by_default() -> None:
    # Re-running the whole gate per null draw is the expensive part — bulk callers
    # (combo scans, the tripwire) must not pay for it unless they ask.
    v = evaluate_survival(_book(np.random.default_rng(9).normal(20.0, 10.0, 60)), thresholds=FAST)
    assert v.null_p is not None
    assert v.null_false_pass_rate is None


def test_max_null_p_gates_a_zero_edge_book() -> None:
    t = SurvivalThresholds(run_montecarlo=False, min_trades=10, max_null_p=0.05,
                           require_positive_return=False, min_psr=0.0)
    v = evaluate_survival(_book([10, -10] * 40), thresholds=t)
    f = next(x for x in v.filters if x.name == "null_p")
    assert f.passed is False
    assert v.passed is False


def test_max_null_p_passes_a_strong_edge() -> None:
    t = SurvivalThresholds(run_montecarlo=False, min_trades=10, max_null_p=0.05)
    v = evaluate_survival(_book(np.random.default_rng(6).normal(20.0, 10.0, 60)), thresholds=t)
    assert next(x for x in v.filters if x.name == "null_p").passed is True


def test_null_disabled_is_a_skip_line() -> None:
    t = SurvivalThresholds(run_montecarlo=False, min_trades=10, run_null=False)
    f = next(x for x in evaluate_survival(_book([5, -1] * 20), thresholds=t).filters
             if x.name == "null_p")
    assert f.passed is None and "disabled" in f.note


def test_null_skipped_below_min_trades() -> None:
    t = SurvivalThresholds(run_montecarlo=False, min_trades=1, null_min_trades=10)
    f = next(x for x in evaluate_survival(_book([5, -1, 4]), thresholds=t).filters
             if x.name == "null_p")
    assert f.passed is None and "skipped" in f.note


def test_wfa_result_uses_the_runs_objective_as_the_statistic() -> None:
    result = SimpleNamespace(
        stitched_trades=_book(np.random.default_rng(8).normal(20.0, 10.0, 60)),
        degradation=None, objective="sortino")
    v = evaluate_wfa_result(result, thresholds=FAST)
    assert "sortino" in next(x for x in v.filters if x.name == "null_p").note
