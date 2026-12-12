"""Pick stability across folds: churn and grid-edge share (wfa/stability.py)."""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from known_edge_adapter import KnownEdgeAdapter  # noqa: E402

from wfa.runner import run_wfa  # noqa: E402
from wfa.stability import _expected_random, pick_stability  # noqa: E402

ORD5 = {"x": {"type": "int", "choices": [1, 2, 3, 4, 5], "default": 3, "help": ""}}
CAT2 = {"c": {"type": "categorical", "choices": ["a", "b"], "default": "a", "help": ""}}


def _folds(*picks: dict) -> dict[int, dict]:
    return dict(enumerate(picks))


@pytest.mark.parametrize("k", range(2, 8))
@pytest.mark.parametrize("ordered", [True, False])
def test_expected_random_distance_is_exact(k: int, ordered: bool) -> None:
    pairs = list(itertools.product(range(k), repeat=2))
    dist = [abs(i - j) / (k - 1) if ordered else float(i != j) for i, j in pairs]
    assert _expected_random(k, ordered) == pytest.approx(sum(dist) / len(dist))


def test_same_pick_every_fold_is_zero() -> None:
    assert pick_stability(_folds(*[{"x": 3}] * 6), ORD5)["churn"] == 0.0


def test_alternating_grid_ends_is_worse_than_random() -> None:
    # every step spans the grid (1.0) vs a random pair's 6/15 = 0.4
    out = pick_stability(_folds(*[{"x": 1}, {"x": 5}] * 4), ORD5)
    assert out["churn"] == pytest.approx(2.5)
    assert (out["lag"], out["n_pairs"]) == (1, 7)


def test_categorical_counts_changes_only() -> None:
    picks = _folds({"c": "a"}, {"c": "b"}, {"c": "b"}, {"c": "a"})
    # 2 changes in 3 pairs vs a random pair's 1/2
    assert pick_stability(picks, CAT2)["churn"] == pytest.approx((2 / 3) / 0.5)


def test_lag_pairs_folds_that_far_apart() -> None:
    # period-2 alternation: every neighbour differs, every pick 2 folds on is the same
    picks = _folds(*[{"c": "a"}, {"c": "b"}] * 4)
    assert pick_stability(picks, CAT2, lag=1)["churn"] == pytest.approx(2.0)
    out = pick_stability(picks, CAT2, lag=2)
    assert (out["churn"], out["n_pairs"]) == (0.0, 6)


def test_skipped_folds_leave_gaps_not_shifts() -> None:
    picks = {0: {"x": 1}, 1: {"x": 1}, 3: {"x": 5}, 4: {"x": 5}}  # fold 2 skipped
    out = pick_stability(picks, ORD5, lag=1)
    assert out["n_pairs"] == 2 and out["churn"] == 0.0   # (0,1) and (3,4); no (1,3) pair


def test_random_picks_churn_near_one() -> None:
    rng = random.Random(7)
    picks = _folds(*[{"x": rng.choice([1, 2, 3, 4, 5]), "c": rng.choice("ab")}
                     for _ in range(5000)])
    assert pick_stability(picks, {**ORD5, **CAT2})["churn"] == pytest.approx(1.0, abs=0.05)


def test_per_param_churn_points_at_the_unstable_param() -> None:
    out = pick_stability(_folds(*[{"x": 3, "c": c} for c in "abab"]), {**ORD5, **CAT2})
    assert out["churn_by_param"] == {"x": 0.0, "c": pytest.approx(2.0)}


def test_no_pair_or_no_live_axis_is_none() -> None:
    assert pick_stability(_folds({"x": 3}), ORD5)["churn"] is None
    assert pick_stability({}, ORD5)["churn"] is None
    assert pick_stability(_folds(*[{"x": 3}] * 3), ORD5, lag=3)["churn"] is None
    dead = {"y": {"type": "int", "choices": [7], "default": 7, "help": ""}}
    assert pick_stability(_folds(*[{"y": 7}] * 3), dead)["churn"] is None
    with pytest.raises(ValueError):
        pick_stability(_folds({"x": 3}), ORD5, lag=0)


def test_axis_with_off_grid_value_is_left_out() -> None:
    out = pick_stability(_folds({"x": 3, "c": "a"}, {"x": 99, "c": "b"}), {**ORD5, **CAT2})
    assert set(out["churn_by_param"]) == {"c"}


def test_grid_edge_share() -> None:
    picks = _folds({"x": 1}, {"x": 5}, {"x": 3}, {"x": 1})
    assert pick_stability(picks, ORD5)["edge_share_by_param"] == {"x": 0.75}
    # categorical axes and 2-choice axes have no meaningful edge
    assert pick_stability(_folds(*[{"c": "a"}] * 3), CAT2)["edge_share_by_param"] == {}


# ── end to end on the §6 KnownEdgeAdapter ─────────────────────────────────────

def _run(edge: float, seed: int):
    return run_wfa(KnownEdgeAdapter(edge=edge, seed=seed), search_method="grid",
                   baselines=(), seed=seed)


def test_runner_pairs_folds_with_disjoint_train_windows() -> None:
    r = _run(0.15, 0)                       # 12-month train, 3-month test
    assert r.param_churn_lag == 4
    assert r.param_churn_n_pairs == len(r.folds) - 4


def test_planted_edge_churns_less_than_noise() -> None:
    """Measured over 20 seeds: noise 0.95 mean (0.55-1.17), planted 0.33 (0-1.09).
    One run is noisy (~16 pairs), so compare means over a few seeds."""
    planted = [_run(0.15, s).param_churn for s in range(6)]
    null = [_run(0.0, s).param_churn for s in range(6)]
    assert sum(planted) / 6 < 0.6, planted
    assert sum(null) / 6 > 0.75, null
