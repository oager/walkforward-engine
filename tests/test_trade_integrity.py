"""Trade rules (IS vs OOS) and unresolved OOS trades."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

from known_edge_adapter import KnownEdgeAdapter  # noqa: E402

from wfa.runner import run_wfa  # noqa: E402

ONE_DAY = pd.Timedelta(days=1)


def _hold(t: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(t["exit_time"], utc=True) - pd.to_datetime(t["entry_time"], utc=True)


class LongEveryTenth(KnownEdgeAdapter):
    """Every 10th trade holds 3 days instead of 6 hours; declares a 1-day max-hold rule."""
    def run(self, params, start, end):
        t = super().run(params, start, end).copy()
        long_ = t["trade_id"] % 10 == 0
        t.loc[long_, "exit_time"] = t.loc[long_, "entry_time"] + pd.Timedelta(days=3)
        return t

    def trade_rules(self):
        return {"max_hold_1d": lambda t: _hold(t) <= ONE_DAY}


def _run(adapter, **kw):
    return run_wfa(adapter, search_method="grid", baselines=(), seed=1, **kw)


# ── trade rules ───────────────────────────────────────────────────────────────

def test_rule_violations_match_a_brute_force_recount() -> None:
    a = LongEveryTenth(seed=2)
    r = _run(a)
    assert r.trade_rules == ("max_hold_1d",)
    expect_oos = int((r.stitched_trades["trade_id"] % 10 == 0).sum())
    expect_is = sum(int((a.run(fr.best_params, fr.fold.train_start, fr.fold.train_end)["trade_id"]
                         % 10 == 0).sum()) for fr in r.folds)
    assert r.rule_violations == {"max_hold_1d": {"is": expect_is, "oos": expect_oos}}
    assert expect_oos > 0
    assert sum(fr.rule_violations_oos["max_hold_1d"] for fr in r.folds) == expect_oos


def test_no_rules_declared_reports_none() -> None:
    r = _run(KnownEdgeAdapter(seed=2))
    assert r.trade_rules == () and r.rule_violations is None
    assert all(fr.rule_violations_oos is None for fr in r.folds)


def test_rules_never_change_the_selection() -> None:
    plain = _run(KnownEdgeAdapter(seed=2))

    class WithRule(KnownEdgeAdapter):
        def trade_rules(self):
            return {"never": lambda t: np.zeros(len(t), dtype=bool)}   # every trade "violates"

    ruled = _run(WithRule(seed=2))
    assert [fr.best_params for fr in ruled.folds] == [fr.best_params for fr in plain.folds]
    assert ruled.rule_violations["never"]["oos"] == len(ruled.stitched_trades)


@pytest.mark.parametrize("rule, match", [
    (lambda t: 1 / 0, "raised"),
    (lambda t: [True], "returned 1 values"),
])
def test_broken_rule_fails_loud(rule, match) -> None:
    class Broken(KnownEdgeAdapter):
        def trade_rules(self):
            return {"bad": rule}

    with pytest.raises(ValueError, match=match):
        _run(Broken(seed=2))


def test_trade_rules_must_be_a_dict_of_callables() -> None:
    class Wrong(KnownEdgeAdapter):
        def trade_rules(self):
            return ["max_hold"]

    with pytest.raises(TypeError):
        _run(Wrong(seed=2))


# ── unresolved OOS trades ─────────────────────────────────────────────────────

class LastTradesOpen(KnownEdgeAdapter):
    """The 5 last trades of the data never close (no exit_time)."""
    def run(self, params, start, end):
        t = super().run(params, start, end).copy()
        t.loc[t["entry_time"].isin(self._entries[-5:]), "exit_time"] = pd.NaT
        return t


class StatusOpen(KnownEdgeAdapter):
    """3 trades carry status "Open" but an exit_time."""
    def run(self, params, start, end):
        t = super().run(params, start, end).copy()
        t.loc[t["entry_time"].isin(self._entries[-3:]), "status"] = " Open "
        return t


class ForcedCloseAtEnd(KnownEdgeAdapter):
    """5-day holds; trades still open when the data ends are closed at its last bar."""
    def __init__(self, **kw):
        super().__init__(hold_days=5, **kw)

    def run(self, params, start, end):
        t = super().run(params, start, end).copy()
        last = pd.Timestamp(self._end)
        t["exit_time"] = t["exit_time"].clip(upper=last)
        return t


def test_open_trades_are_counted_in_the_last_fold() -> None:
    r = _run(LastTradesOpen(seed=2))
    assert r.n_oos_open_trades == 5
    assert r.folds[-1].n_oos_open == 5 and all(fr.n_oos_open == 0 for fr in r.folds[:-1])


def test_status_open_counts_even_with_an_exit_time() -> None:
    assert _run(StatusOpen(seed=2)).n_oos_open_trades == 3


def test_forced_closes_at_the_last_bar_are_counted() -> None:
    a = ForcedCloseAtEnd(seed=2)
    r = _run(a)
    natural_exit = a._entries + pd.Timedelta(days=5)
    expected = int((natural_exit >= pd.Timestamp(a._end)).sum())
    assert expected > 0
    assert (r.n_oos_exits_at_data_end, r.n_oos_open_trades) == (expected, 0)


def test_clean_trades_report_zero() -> None:
    r = _run(KnownEdgeAdapter(seed=2))
    assert (r.n_oos_open_trades, r.n_oos_exits_at_data_end) == (0, 0)


def test_no_exit_time_is_unavailable_not_clean() -> None:
    class NoExit(KnownEdgeAdapter):
        def run(self, params, start, end):
            return super().run(params, start, end).drop(columns=["exit_time"])

    r = _run(NoExit(seed=2), window_check="off")
    assert (r.n_oos_open_trades, r.n_oos_exits_at_data_end) == (None, None)


# ── CLI lines ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("run_wfa_integrity_under_test",
                                                  REPO / "scripts" / "run_wfa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake(**kw):
    base = dict(rule_violations=None, stitched_trades=pd.DataFrame({"pnl": [1.0] * 200}),
                n_oos_open_trades=0, n_oos_exits_at_data_end=0)
    return SimpleNamespace(**{**base, **kw})


def test_rules_line_flags_in_sample_only(cli) -> None:
    line = cli._rules_line(_fake(rule_violations={"max_hold": {"is": 0, "oos": 10}}))
    assert "max_hold IS 0 · OOS 10 of 200 (5.0%)" in line and "in-sample only" in line
    both = cli._rules_line(_fake(rule_violations={"max_hold": {"is": 4, "oos": 10}}))
    assert "in-sample only" not in both
    assert "none declared" in cli._rules_line(_fake())


def test_open_line(cli) -> None:
    assert "mark, not an outcome" in cli._open_line(_fake(n_oos_open_trades=2))
    assert "mark" not in cli._open_line(_fake())
    assert "n/a" in cli._open_line(_fake(n_oos_open_trades=None))
