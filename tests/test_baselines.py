"""Same-fold baselines — design docs/design/2026-09-27-harness-integrity-controls.md §3.

Alongside each fold's selected config, the runner scores two baselines on the SAME
OOS window: the adapter's declared default config (ParamSpec.default — usually the
incumbent) and K random configs drawn from the same param_schema. That answers
"is the optimiser adding anything?":
  selected >> random, >> default  -> optimisation does real work
  selected ~= random              -> the search space is (un)profitable, not the pick
  selected <  default             -> the optimiser is fitting noise (config-switching trap)
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from wfa.runner import run_wfa


def _dt(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _trades(start: datetime, end: datetime, win: float) -> pd.DataFrame:
    """Weekly trades inside [start, end): two wins of `win`, then a -5 loss."""
    rows, t, i = [], start, 0
    while t < end:
        rows.append({"entry_time": t, "exit_time": t + timedelta(hours=6),
                     "pnl": float(win) if i % 3 else -5.0})
        t += timedelta(days=7)
        i += 1
    return pd.DataFrame(rows)


def _is_window(start: datetime, end: datetime) -> bool:
    return (end - start).days > 120   # train windows are 6 months, test windows 3


class _Base:
    bot_name = "baselinetest"
    timeframe = "1d"

    def param_schema(self) -> dict:
        return {"k": {"type": "float", "choices": [1.0, 2.0, 3.0, 4.0, 5.0],
                      "default": 3.0, "help": ""}}

    def recommended_windows(self) -> tuple[int, int]:
        return (6, 3)

    def default_objective(self) -> str:
        return "sortino"

    def data_snapshot_path(self) -> Path:
        return Path("/dev/null")

    def data_range(self) -> tuple[datetime, datetime]:
        return _dt(2020), _dt(2022)


class IdenticalAdapter(_Base):
    """Every config trades identically — the optimiser cannot add anything."""

    def run(self, params, start, end):
        return _trades(start, end, win=10.0)


class MonotoneAdapter(_Base):
    """Higher k is better in-sample AND out-of-sample — optimisation works."""

    def run(self, params, start, end):
        return _trades(start, end, win=10.0 * params["k"])


class FlipAdapter(_Base):
    """Higher k is better in-sample but WORSE out-of-sample — pure overfit."""

    def run(self, params, start, end):
        k = params["k"] if _is_window(start, end) else 6.0 - params["k"]
        return _trades(start, end, win=10.0 * k)


class CountingAdapter(IdenticalAdapter):
    def __init__(self) -> None:
        self.oos_calls = 0

    def run(self, params, start, end):
        if not _is_window(start, end):
            self.oos_calls += 1
        return super().run(params, start, end)


class DefaultRaisesAdapter(MonotoneAdapter):
    def run(self, params, start, end):
        if params["k"] == 3.0:
            raise RuntimeError("default config broken")
        return super().run(params, start, end)


def test_identical_configs_sit_at_the_median_with_zero_value_add() -> None:
    r = run_wfa(IdenticalAdapter(), search_budget=5)
    assert r.folds
    for fr in r.folds:
        assert fr.selection_percentile == pytest.approx(50.0)
        assert fr.value_add_vs_random == pytest.approx(0.0)
        assert fr.value_add_vs_default == pytest.approx(0.0)
    assert r.selection_percentile == pytest.approx(50.0)
    assert r.value_add_vs_random == pytest.approx(0.0)
    assert r.value_add_vs_default == pytest.approx(0.0)


def test_working_optimiser_ranks_high_and_beats_the_default() -> None:
    r = run_wfa(MonotoneAdapter(), search_budget=5)
    for fr in r.folds:
        assert fr.selection_percentile >= 90.0
        assert fr.value_add_vs_default > 0
    assert r.value_add_vs_default > 0


def test_overfitting_optimiser_ranks_low_and_loses_to_the_default() -> None:
    r = run_wfa(FlipAdapter(), search_budget=5)
    for fr in r.folds:
        assert fr.selection_percentile <= 10.0
        assert fr.value_add_vs_default < 0
    assert r.value_add_vs_default < 0


def test_baselines_off_costs_nothing_and_reports_none() -> None:
    a = CountingAdapter()
    r = run_wfa(a, search_budget=5, baselines=())
    assert a.oos_calls == len(r.folds)            # only the selected config's OOS run
    assert r.selection_percentile is None
    assert r.value_add_vs_default is None


def test_baseline_k_sets_the_number_of_random_oos_runs() -> None:
    a = CountingAdapter()
    r = run_wfa(a, search_budget=5, baselines=("default", "random"), baseline_k=3)
    assert a.oos_calls == len(r.folds) * (1 + 1 + 3)   # selected + default + 3 random


def test_random_draws_are_capped_by_the_grid_size() -> None:
    a = CountingAdapter()
    r = run_wfa(a, search_budget=5, baselines=("random",), baseline_k=50)
    assert a.oos_calls == len(r.folds) * (1 + 5)       # only 5 distinct configs exist
    assert all(len(fr.baseline_random_oos) == 5 for fr in r.folds)


def test_a_failing_baseline_is_recorded_not_fatal() -> None:
    r = run_wfa(DefaultRaisesAdapter(), search_budget=5)
    assert r.folds
    assert r.n_failed_folds == 0                       # the selected config's OOS is untouched
    assert r.n_baseline_errors >= len(r.folds)
    for fr in r.folds:
        assert fr.value_add_vs_default is None
        assert fr.selection_percentile is not None     # random baselines still ran


def test_same_seed_same_baselines() -> None:
    a = run_wfa(MonotoneAdapter(), search_budget=5, baseline_k=3, seed=7)
    b = run_wfa(MonotoneAdapter(), search_budget=5, baseline_k=3, seed=7)
    assert [f.selection_percentile for f in a.folds] == [f.selection_percentile for f in b.folds]


def test_unknown_baseline_is_rejected() -> None:
    with pytest.raises(ValueError, match="baselines"):
        run_wfa(IdenticalAdapter(), search_budget=5, baselines=("default", "buy_and_hold"))
