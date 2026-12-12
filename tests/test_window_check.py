"""Fold-window assertions — design docs/design/2026-09-27-harness-integrity-controls.md §1.

Every adapter.run(params, start, end) must return trades that ENTER inside
[start, end). An OOS trade entering outside its test window is an adapter bug
(lookahead or a window leak); an IS-best trade that EXITS at/after test_start
means in-sample selection saw P&L realised inside the blind window — the leak
purge_days exists to prevent. Adapters whose trades carry no timestamps get the
check reported as unavailable (None), never silently as clean (0).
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


class _Base:
    bot_name = "windowtest"
    timeframe = "1d"

    def param_schema(self) -> dict:
        return {"k": {"type": "float", "choices": [1.0], "default": 1.0, "help": ""}}

    def recommended_windows(self) -> tuple[int, int]:
        return (6, 3)

    def default_objective(self) -> str:
        return "sortino"

    def data_snapshot_path(self) -> Path:
        return Path("/dev/null")

    def data_range(self) -> tuple[datetime, datetime]:
        return _dt(2020), _dt(2022)


def _weekly(start: datetime, end: datetime, hold_days: float, naive: bool = False) -> pd.DataFrame:
    """One trade per 7 days entering inside [start, end), each held `hold_days`."""
    rows, t, i = [], start, 0
    while t < end:
        exit_t = t + timedelta(days=hold_days)
        e, x = (t.replace(tzinfo=None), exit_t.replace(tzinfo=None)) if naive else (t, exit_t)
        rows.append({"entry_time": e, "exit_time": x, "pnl": 10.0 if i % 3 else -5.0})
        t += timedelta(days=7)
        i += 1
    return pd.DataFrame(rows)


class CleanAdapter(_Base):
    """Trades close the same day they open, strictly inside the window."""

    def run(self, params, start, end):
        return _weekly(start, end, hold_days=0.25)


class HoldPastEndAdapter(_Base):
    """5-day holds: trades opened near the window end close after it."""

    def run(self, params, start, end):
        return _weekly(start, end, hold_days=5)


class EarlyEntryAdapter(_Base):
    """Emits one trade dated BEFORE the requested start — a window leak."""

    def run(self, params, start, end):
        df = _weekly(start, end, hold_days=0.25)
        early = pd.DataFrame([{"entry_time": start - timedelta(days=3),
                               "exit_time": start - timedelta(days=2), "pnl": 50.0}])
        return pd.concat([early, df], ignore_index=True)


class NoTimestampsAdapter(_Base):
    """Returns pnl only — the check cannot run and must say so."""

    def run(self, params, start, end):
        return pd.DataFrame({"pnl": [10.0, -5.0, 10.0] * 8})


class NaiveTimestampsAdapter(_Base):
    """tz-naive timestamps: treated as UTC, never a TypeError."""

    def run(self, params, start, end):
        return _weekly(start, end, hold_days=0.25, naive=True)


def test_clean_adapter_has_zero_violations() -> None:
    r = run_wfa(CleanAdapter(), search_budget=1)
    assert r.folds
    for fr in r.folds:
        assert fr.n_is_entries_outside == 0
        assert fr.n_oos_entries_outside == 0
        assert fr.n_is_exits_after_test_start == 0
    assert r.n_oos_entries_outside == 0
    assert r.n_is_exits_after_test_start == 0
    assert r.window_check == "warn"


def test_default_mode_is_warn_and_does_not_fail_folds() -> None:
    r = run_wfa(EarlyEntryAdapter(), search_budget=1)
    assert r.window_check == "warn"
    assert r.n_oos_entries_outside > 0
    assert r.n_is_entries_outside > 0
    assert r.n_failed_folds == 0


def test_error_mode_fails_the_fold_through_oos_error() -> None:
    r = run_wfa(EarlyEntryAdapter(), search_budget=1, window_check="error")
    assert r.folds
    assert r.n_failed_folds == len(r.folds)
    for fr in r.folds:
        assert fr.oos_error is not None and fr.oos_error.startswith("WindowViolation")
        assert fr.oos_trades.empty  # contaminated OOS evidence is not stitched


def test_hold_past_window_end_is_counted_as_is_exits_inside_oos() -> None:
    r = run_wfa(HoldPastEndAdapter(), search_budget=1, purge_days=0)
    assert r.n_is_exits_after_test_start > 0
    assert r.n_oos_entries_outside == 0  # exits past test_end are adapter policy, not violations


def test_purge_longer_than_the_hold_removes_the_leak() -> None:
    r = run_wfa(HoldPastEndAdapter(), search_budget=1, purge_days=10)
    assert r.n_is_exits_after_test_start == 0


def test_missing_timestamps_report_unavailable_not_clean() -> None:
    r = run_wfa(NoTimestampsAdapter(), search_budget=1)
    assert r.folds
    for fr in r.folds:
        assert fr.n_oos_entries_outside is None
        assert fr.n_is_entries_outside is None
        assert fr.n_is_exits_after_test_start is None
    assert r.n_oos_entries_outside is None


def test_missing_timestamps_never_fail_a_fold_even_in_error_mode() -> None:
    r = run_wfa(NoTimestampsAdapter(), search_budget=1, window_check="error")
    assert r.n_failed_folds == 0


def test_naive_timestamps_are_treated_as_utc() -> None:
    r = run_wfa(NaiveTimestampsAdapter(), search_budget=1)
    assert r.n_oos_entries_outside == 0


def test_off_mode_skips_the_check() -> None:
    r = run_wfa(EarlyEntryAdapter(), search_budget=1, window_check="off")
    assert r.window_check == "off"
    assert r.n_oos_entries_outside is None
    assert r.n_failed_folds == 0


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="window_check"):
        run_wfa(CleanAdapter(), search_budget=1, window_check="strict")
