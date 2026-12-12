"""purge_days="auto": the embargo measured from the strategy's own trades (design §5)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

from known_edge_adapter import KnownEdgeAdapter  # noqa: E402

from wfa.runner import measure_purge_days, run_wfa  # noqa: E402


def _run(adapter, purge_days):
    return run_wfa(adapter, search_method="grid", baselines=(), purge_days=purge_days, seed=1)


def test_fixed_five_day_hold_measures_five() -> None:
    assert measure_purge_days(KnownEdgeAdapter(hold_days=5)) == 5


def test_fractional_hold_rounds_up() -> None:
    assert measure_purge_days(KnownEdgeAdapter(hold_days=2.2)) == 3


def test_auto_stops_the_leak_that_zero_lets_through() -> None:
    adapter = KnownEdgeAdapter(hold_days=5)
    leaky = _run(adapter, 0)
    assert leaky.n_is_exits_after_test_start > 0      # IS trades realised inside the OOS window
    assert (leaky.purge_days, leaky.purge_auto) == (0, False)

    auto = _run(adapter, "auto")
    assert (auto.purge_days, auto.purge_auto) == (5, True)
    assert auto.n_is_exits_after_test_start == 0


def test_explicit_int_is_unchanged() -> None:
    r = _run(KnownEdgeAdapter(hold_days=5), 7)
    assert (r.purge_days, r.purge_auto) == (7, False)


def test_auto_without_timestamps_fails_loud() -> None:
    class NoExitTimes(KnownEdgeAdapter):
        def run(self, params, start, end):
            return super().run(params, start, end).drop(columns=["exit_time"])

    with pytest.raises(ValueError, match="entry_time and exit_time"):
        _run(NoExitTimes(), "auto")


def test_auto_with_no_closed_trade_fails_loud() -> None:
    class NeverClosed(KnownEdgeAdapter):
        def run(self, params, start, end):
            return super().run(params, start, end).assign(exit_time=None)

    with pytest.raises(ValueError, match="no trade has both"):
        _run(NeverClosed(), "auto")


def test_unknown_string_is_refused() -> None:
    with pytest.raises(ValueError, match="'auto'"):
        _run(KnownEdgeAdapter(), "measured")


def test_cli_accepts_auto_and_refuses_junk() -> None:
    spec = importlib.util.spec_from_file_location("run_wfa_purge_under_test",
                                                  REPO / "scripts" / "run_wfa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._purge_days_arg("auto") == "auto"
    assert mod._purge_days_arg("4") == 4
    for bad in ("-1", "soon"):
        with pytest.raises(argparse.ArgumentTypeError):
            mod._purge_days_arg(bad)
