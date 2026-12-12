"""KnownEdgeAdapter — a synthetic strategy with a known answer (design §6).

One trade per weekday per "arm". Every arm's pnl is drawn i.i.d. around a mean `mu`;
only the planted arm has mu > 0 (and with edge=0 no arm does). The draws are fixed
per (seed, arm) at construction, so any window always sees the same trades: IS
re-runs, overlapping windows and OOS runs are consistent, as with real data.

Unlike tests/test_runner_synthetic.py::SyntheticAdapter (deterministic, always
profitable, no timestamps) this one has noise, fat tails on request, and real
entry/exit times, so it can measure whether the engine detects an edge that is
there and rejects one that isn't.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

N_ARMS = 5
PLANTED_ARM = 2


class KnownEdgeAdapter:
    bot_name = "known_edge"
    timeframe = "1d"

    def __init__(self, *, edge: float = 0.15, sigma: float = 50.0, tails: str = "normal",
                 hold_days: float = 0.25, seed: int = 0,
                 start: datetime = datetime(2016, 1, 1, tzinfo=UTC),
                 end: datetime = datetime(2022, 1, 1, tzinfo=UTC)) -> None:
        """edge: planted arm's mean pnl in units of sigma (0 = NULL, no arm has an edge).
        sigma: per-trade pnl standard deviation, in dollars.
        tails: "normal" or "t3" (Student-t, df 3, rescaled to the same sigma).
        hold_days: every trade exits this long after it enters."""
        if tails not in ("normal", "t3"):
            raise ValueError(f"tails must be 'normal' or 't3', got {tails!r}")
        self._start, self._end = start, end
        entries = pd.date_range(start, end, freq="B", inclusive="left") + pd.Timedelta(hours=14)
        self._entries = entries
        exits = entries + pd.Timedelta(days=hold_days)
        self._frames: dict[int, pd.DataFrame] = {}
        for arm in range(N_ARMS):
            rng = np.random.default_rng([seed, arm])
            if tails == "normal":
                z = rng.standard_normal(len(entries))
            else:
                z = rng.standard_t(3, len(entries)) / np.sqrt(3.0)  # t3 variance is 3
            mu = edge * sigma if arm == PLANTED_ARM else 0.0
            pnl = mu + sigma * z
            self._frames[arm] = pd.DataFrame({
                "trade_id": np.arange(len(entries)),
                "symbol": "SYN",
                "side": "long",
                "entry_time": entries,
                "entry_price": 100.0,
                "exit_time": exits,
                "exit_price": 100.0 + pnl,
                "size": 1.0,
                "pnl": pnl,
                "fees": 0.0,
                "status": "closed",
            })

    def param_schema(self) -> dict:
        return {"arm": {"type": "categorical", "choices": list(range(N_ARMS)), "default": 0,
                        "help": f"which arm to trade; arm {PLANTED_ARM} carries the planted edge"}}

    def recommended_windows(self) -> tuple[int, int]:
        return (12, 3)

    def default_objective(self) -> str:
        return "sortino"

    def data_snapshot_path(self) -> Path:
        return Path("/dev/null")

    def data_range(self) -> tuple[datetime, datetime]:
        return self._start, self._end

    def run(self, params: dict, start: datetime, end: datetime) -> pd.DataFrame:
        """Trades of the chosen arm that ENTER inside [start, end)."""
        lo, hi = self._entries.searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
        return self._frames[int(params["arm"])].iloc[lo:hi].reset_index(drop=True)
