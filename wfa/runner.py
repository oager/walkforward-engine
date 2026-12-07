"""WFA orchestrator — runs the full walk-forward optimization loop.

For each fold:
  1. Build a search iterator over the param space.
  2. For each trial: run adapter.run(params, train_start, train_end) → IS trades.
  3. Score with the chosen objective; gate on min_trades.
  4. Pick the best IS params for this fold.
  5. Run adapter.run(best_params, test_start, test_end) → OOS trades.

Stitch all OOS trades chronologically. Compute stitched-OOS metrics and
return degradation (fraction of IS return that was curve-fit, compared on a
per-month basis over folds where both IS re-run and OOS run succeeded).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from wfa.adapter import BacktestAdapter
from wfa.folds import Fold, generate_folds
from wfa.metrics import OOSMetrics, compute_oos_metrics, return_degradation
from wfa.objectives import compute_objective
from wfa.search import make_search
from wfa.stability import pick_stability

logger = logging.getLogger(__name__)

WINDOW_CHECK_MODES = ("warn", "error", "off")
BASELINE_KINDS = ("default", "random")


# ── result types ──────────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold: Fold
    best_params: dict
    is_objective: float      # best IS objective value
    is_return: float         # IS total return (for degradation calc)
    oos_trades: pd.DataFrame
    oos_n_trades: int
    # Additive fields (defaults keep old positional construction working):
    n_trials: int = 0              # IS trials actually run for this fold
    is_error: str | None = None    # IS re-run raised — is_return is NOT market data
    oos_error: str | None = None   # OOS run raised — oos_trades empty is NOT a quiet market
    # Fold-window checks (design §1). None = not checked, or the adapter's trades
    # carry no entry_time/exit_time — "unavailable", never "clean".
    n_is_entries_outside: int | None = None         # summed over every IS trial
    n_oos_entries_outside: int | None = None
    n_is_exits_after_test_start: int | None = None  # IS-best trades realised inside the OOS window
    # Same-fold baselines (design §3). None = baselines off, or this fold's OOS failed.
    baseline_default_oos: pd.DataFrame | None = None  # adapter's default config on this OOS window
    baseline_random_oos: list | None = None           # K random configs' OOS trades (None = that run raised)
    n_baseline_errors: int = 0
    selection_percentile: float | None = None  # selected OOS objective's percentile among random configs (0-100)
    value_add_vs_random: float | None = None   # selected OOS objective - median random OOS objective
    value_add_vs_default: float | None = None  # selected OOS objective - default config's OOS objective
    # Trade rules (adapter.trade_rules): violations by the selected config, per rule.
    # None = no rules declared, or that side didn't run.
    rule_violations_is: dict | None = None
    rule_violations_oos: dict | None = None
    # Unresolved OOS trades. None = the trades carry no parseable exit_time.
    n_oos_open: int | None = None              # no exit yet (exit_time missing, or status "open")
    n_oos_exit_at_data_end: int | None = None  # "closed" at/after the data's last bar


@dataclass
class WFAResult:
    bot_name: str
    objective: str
    search_method: str
    train_months: int
    test_months: int
    folds: list[FoldResult]
    stitched_trades: pd.DataFrame
    stitched_metrics: OOSMetrics
    mean_is_return: float
    degradation: float | None  # per-month basis over matched folds; None if not computable
    seed: int
    # Additive fields (defaults keep old positional construction working):
    n_folds_generated: int = 0        # folds generated (incl. skipped "no valid IS params" folds)
    n_failed_folds: int = 0           # folds whose OOS blind test raised — LOST EVIDENCE (verdict-invalidating)
    n_degradation_unavailable: int = 0  # folds whose IS re-run raised but OOS succeeded — degradation-only, verdict still valid
    n_trials_total: int = 0           # total IS trials across ALL generated folds (for DSR)
    mean_is_return_per_month: float = 0.0   # mean IS return / train_months (matched folds)
    oos_return_per_month: float = 0.0       # matched-fold OOS return / (n_matched * test_months)
    # Fold-window check totals across folds (design §1). None = unavailable/not checked.
    window_check: str = "off"
    n_is_entries_outside: int | None = None
    n_oos_entries_outside: int | None = None
    n_is_exits_after_test_start: int | None = None
    # Same-fold baselines, stitched over the folds where the selected config AND every
    # requested baseline ran (design §3). None = baselines off / no matched fold.
    baselines: tuple = ()
    baseline_k: int = 0
    n_baseline_errors: int = 0
    n_baseline_matched_folds: int = 0
    selection_percentile: float | None = None
    value_add_vs_random: float | None = None
    value_add_vs_default: float | None = None
    # Embargo actually applied (design §5); purge_auto = it was measured, not chosen.
    purge_days: int = 0
    purge_auto: bool = False
    # Pick stability across folds (wfa/stability.py); informational, never gates.
    param_churn: float | None = None              # 0 = same pick every fold, ~1 = random
    param_churn_lag: int = 0                      # folds apart: train windows disjoint
    param_churn_n_pairs: int = 0
    param_churn_by_param: dict | None = None
    grid_edge_share_by_param: dict | None = None  # share of picks at a grid boundary
    # Trade rules, summed over folds: {rule: {"is": n, "oos": n}}. A rule that holds IS
    # but breaks OOS was selected for, not enforced. None = no rules declared.
    trade_rules: tuple = ()
    rule_violations: dict | None = None
    # Unresolved OOS trades, summed over folds. None = no exit_time to check.
    n_oos_open_trades: int | None = None
    n_oos_exits_at_data_end: int | None = None


# ── orchestrator ──────────────────────────────────────────────────────────────

def run_wfa(
    adapter: BacktestAdapter,
    train_months: int | None = None,
    test_months: int | None = None,
    objective_name: str | None = None,
    search_method: str = "random",
    search_budget: int = 100,
    min_trades_per_fold: int = 10,
    seed: int = 42,
    initial_capital: float = 10_000.0,
    purge_days: int | str = 0,
    window_check: str = "warn",
    baselines: tuple[str, ...] = ("default", "random"),
    baseline_k: int = 20,
) -> WFAResult:
    """Run walk-forward analysis on the given adapter.

    Args:
        adapter:           Bot adapter implementing BacktestAdapter.
        train_months:      Training window length. Defaults to adapter.recommended_windows()[0].
        test_months:       Blind-test window length. Defaults to adapter.recommended_windows()[1].
        objective_name:    Objective to optimise. Defaults to adapter.default_objective().
        search_method:     "random", "grid", or "optuna".
        search_budget:     Number of IS trials per fold (ignored for "grid").
        min_trades_per_fold: Trials with fewer trades get objective = -inf.
        seed:              Random seed for reproducibility.
        initial_capital:   Starting equity for metrics calc only (adapter handles $ sizing).
        purge_days:        Embargo — trim this many days off each fold's train END so a
                           boundary-straddling trade cannot leak IS info into OOS. Default 0 (off).
                           "auto" = measure it: the p95 holding time of the adapter's default
                           config over its full data_range(), in days, rounded up (design §5).
        window_check:      "warn" (default) | "error" | "off". Checks every adapter.run()
                           result: trades must ENTER inside the requested window, and
                           IS-best trades must not EXIT at/after test_start. "warn" logs
                           and records counts; "error" also fails the fold (recorded as
                           oos_error, so it counts in n_failed_folds); "off" skips it.
        baselines:         Which same-fold baselines to score on each OOS window (design §3):
                           "default" = the adapter's ParamSpec defaults, "random" = K random
                           configs from the same param_schema. () turns them off. They answer
                           "is the optimiser adding anything?" and never change a fold's result.
        baseline_k:        Random baseline configs per fold (capped at the grid size — the
                           draw is without replacement). OOS runs only, no IS search.
    """
    if window_check not in WINDOW_CHECK_MODES:
        raise ValueError(f"window_check must be one of {WINDOW_CHECK_MODES}, got {window_check!r}")
    baselines = tuple(baselines)
    if not set(baselines) <= set(BASELINE_KINDS):
        raise ValueError(f"baselines must be drawn from {BASELINE_KINDS}, got {baselines!r}")
    if baseline_k < 0:
        raise ValueError(f"baseline_k must be >= 0, got {baseline_k}")
    rec_train, rec_test = adapter.recommended_windows()
    if train_months is None:
        train_months = rec_train
    if test_months is None:
        test_months = rec_test
    if objective_name is None:
        objective_name = adapter.default_objective()

    data_start, data_end = adapter.data_range()
    schema = adapter.param_schema()

    purge_auto = purge_days == "auto"
    if purge_auto:
        purge_days = measure_purge_days(adapter)
        logger.info("purge_days='auto' -> %d (p95 holding time of the default config)", purge_days)
    elif isinstance(purge_days, str):
        raise ValueError(f"purge_days must be an int >= 0 or 'auto', got {purge_days!r}")

    folds = generate_folds(data_start, data_end, train_months, test_months, purge_days=purge_days)
    if not folds:
        logger.warning(
            "No folds generated for %s (data %s–%s, train=%d, test=%d)",
            adapter.bot_name, data_start, data_end, train_months, test_months,
        )
        empty_trades = pd.DataFrame(columns=["pnl"])
        empty_metrics = compute_oos_metrics(empty_trades, initial_capital)
        return WFAResult(
            bot_name=adapter.bot_name,
            objective=objective_name,
            search_method=search_method,
            train_months=train_months,
            test_months=test_months,
            folds=[],
            stitched_trades=empty_trades,
            stitched_metrics=empty_metrics,
            mean_is_return=0.0,
            degradation=None,
            seed=seed,
            window_check=window_check,
            baselines=baselines,
            baseline_k=baseline_k,
            purge_days=purge_days,
            purge_auto=purge_auto,
        )

    checking = window_check != "off"
    rules = _trade_rules(adapter)
    default_params = {name: spec["default"] for name, spec in schema.items()}
    fold_results: list[FoldResult] = []
    fold_seed = seed
    n_trials_total = 0

    for fold in folds:
        logger.info(
            "Fold %d/%d  IS %s→%s  OOS %s→%s",
            fold.index + 1, len(folds),
            fold.train_start.date(), fold.train_end.date(),
            fold.test_start.date(), fold.test_end.date(),
        )

        searcher = make_search(search_method, schema, search_budget, seed=fold_seed)
        fold_seed += 1  # different seed each fold for random/optuna

        best_params: dict = {}
        best_score: float = float("-inf")
        trial_num = 0
        is_outside: int | None = 0 if checking else None

        for params in searcher:
            try:
                is_trades = adapter.run(params, fold.train_start, fold.train_end)
            except Exception as exc:
                logger.warning("IS run failed (fold %d, params %s): %s", fold.index, params, exc)
                score = float("-inf")
            else:
                if checking:
                    is_outside = _add_known(
                        is_outside, _entries_outside(is_trades, fold.train_start, fold.train_end))
                is_equity = _build_equity_list(is_trades, initial_capital)
                score = compute_objective(
                    objective_name, is_trades, is_equity, min_trades=min_trades_per_fold
                )

            if hasattr(searcher, "report_score"):
                searcher.report_score(trial_num, score)

            if score > best_score:
                best_score = score
                best_params = params
            trial_num += 1

        n_trials_total += trial_num

        if not best_params:
            logger.warning("Fold %d: no valid IS params found — skipping OOS.", fold.index)
            continue

        # IS return for degradation calc (re-run best params on IS window)
        is_error: str | None = None
        is_trades_best: pd.DataFrame | None = None
        try:
            is_trades_best = adapter.run(best_params, fold.train_start, fold.train_end)
            is_equity = _build_equity_list(is_trades_best, initial_capital)
            is_ret = _total_return(is_equity)
        except Exception as exc:
            logger.warning("IS re-run failed (fold %d): %s", fold.index, exc)
            is_ret = float("-inf")
            is_error = f"{type(exc).__name__}: {exc}"

        # OOS blind test with best IS params — a raised OOS run is recorded as a
        # FOLD FAILURE, not silently counted as a 0-trade fold (swallowed-exception
        # incident class).
        oos_error: str | None = None
        try:
            oos_trades = adapter.run(best_params, fold.test_start, fold.test_end)
        except Exception as exc:
            logger.error("OOS run failed (fold %d): %s", fold.index, exc)
            oos_trades = pd.DataFrame(columns=["pnl"])
            oos_error = f"{type(exc).__name__}: {exc}"

        # Fold-window checks (design §1). A trade outside its window is never correct,
        # whatever the strategy; the mode only sets how loudly it fails.
        oos_outside: int | None = None
        is_exits_leak: int | None = None
        if checking:
            if oos_error is None:
                oos_outside = _entries_outside(oos_trades, fold.test_start, fold.test_end)
            if is_trades_best is not None:
                is_exits_leak = _exits_at_or_after(is_trades_best, fold.test_start)
            if any((is_outside, oos_outside, is_exits_leak)):
                msg = (f"WindowViolation: fold {fold.index} — IS entries outside train window="
                       f"{is_outside}, OOS entries outside test window={oos_outside}, "
                       f"IS-best exits at/after test_start={is_exits_leak}")
                if window_check == "error" and oos_error is None:
                    # Contaminated OOS evidence is not stitched; the fold counts as failed.
                    logger.error(msg)
                    oos_error = msg
                    oos_trades = pd.DataFrame(columns=["pnl"])
                else:
                    logger.warning(msg)

        # Trade rules and unresolved OOS trades, on the selected config's trades. Report only.
        rules_is = (_rule_violations(rules, is_trades_best)
                    if rules and is_trades_best is not None else None)
        rules_oos = _rule_violations(rules, oos_trades) if rules and oos_error is None else None
        n_open = n_at_end = None
        if oos_error is None:
            n_open, n_at_end = _unresolved(oos_trades, data_end)

        oos_metrics = compute_oos_metrics(oos_trades, initial_capital)

        # Same-fold baselines (design §3): the default config and K random configs on
        # THIS fold's OOS window. Skipped when the selected OOS failed — nothing to compare.
        bl_default: pd.DataFrame | None = None
        bl_random: list | None = None
        n_bl_err = 0
        pct = va_rand = va_def = None
        if baselines and oos_error is None:
            sel_score = _oos_score(oos_trades, objective_name, initial_capital)
            if "default" in baselines:
                bl_default, err = _run_baseline(adapter, default_params, fold)
                n_bl_err += err
            if "random" in baselines:
                bl_random = []
                for params in make_search("random", schema, baseline_k,
                                          seed=seed + 100_000 + fold.index):
                    trades, err = _run_baseline(adapter, params, fold)
                    bl_random.append(trades)
                    n_bl_err += err
                rand_scores = [_oos_score(t, objective_name, initial_capital)
                               for t in bl_random if t is not None]
                pct = _percentile(sel_score, rand_scores)
                va_rand = _value_add(sel_score, rand_scores)
            if bl_default is not None:
                va_def = _value_add(sel_score, [_oos_score(bl_default, objective_name,
                                                           initial_capital)])

        fold_results.append(FoldResult(
            fold=fold,
            best_params=best_params,
            is_objective=best_score,
            is_return=is_ret,
            oos_trades=oos_trades,
            oos_n_trades=len(oos_trades),
            n_trials=trial_num,
            is_error=is_error,
            oos_error=oos_error,
            n_is_entries_outside=is_outside,
            n_oos_entries_outside=oos_outside,
            n_is_exits_after_test_start=is_exits_leak,
            baseline_default_oos=bl_default,
            baseline_random_oos=bl_random,
            n_baseline_errors=n_bl_err,
            selection_percentile=pct,
            value_add_vs_random=va_rand,
            value_add_vs_default=va_def,
            rule_violations_is=rules_is,
            rule_violations_oos=rules_oos,
            n_oos_open=n_open,
            n_oos_exit_at_data_end=n_at_end,
        ))

        logger.info(
            "Fold %d: best=%s  IS_obj=%.3f  OOS_n=%d  OOS_sortino=%.3f",
            fold.index, best_params, best_score, len(oos_trades), oos_metrics.sortino,
        )

    # Stitch OOS trades chronologically
    if fold_results:
        parts = [fr.oos_trades for fr in fold_results if not fr.oos_trades.empty]
        if parts:
            stitched_trades = pd.concat(parts, ignore_index=True)
            if "exit_time" in stitched_trades.columns:
                stitched_trades = stitched_trades.sort_values("exit_time").reset_index(drop=True)
        else:
            stitched_trades = pd.DataFrame(columns=["pnl"])
    else:
        logger.error("All folds skipped — no valid IS params found across any fold.")
        stitched_trades = pd.DataFrame(columns=["pnl"])

    stitched_metrics = compute_oos_metrics(stitched_trades, initial_capital)

    # A fold's OOS blind test raising = LOST EVIDENCE — its verdict is invalid
    # (the swallowed-exception class). An IS re-run raising while OOS succeeded is
    # DEGRADATION-ONLY: the OOS blind test still stands, only the curve-fit
    # comparison for that fold is unavailable — it must NOT invalidate the run.
    n_failed_folds = sum(1 for fr in fold_results if fr.oos_error)
    n_degradation_unavailable = sum(1 for fr in fold_results if fr.is_error and not fr.oos_error)

    is_returns = [fr.is_return for fr in fold_results if math.isfinite(fr.is_return)]
    mean_is_return = float(sum(is_returns) / len(is_returns)) if is_returns else 0.0

    # Degradation on a PER-MONTH basis over MATCHED folds only:
    #   - mean per-fold IS return spans train_months; stitched OOS spans
    #     len(folds)*test_months — dividing them raw measures the window-length
    #     ratio, not curve-fit decay. Normalize both sides to return-per-month.
    #   - a fold contributes only if BOTH its IS re-run and its OOS run succeeded,
    #     so a broken side cannot skew the comparison asymmetrically.
    matched = [
        fr for fr in fold_results
        if fr.is_error is None and fr.oos_error is None and math.isfinite(fr.is_return)
    ]
    mean_is_return_per_month = 0.0
    oos_return_per_month = 0.0
    degradation: float | None = None
    if matched:
        mean_is_matched = float(sum(fr.is_return for fr in matched) / len(matched))
        mean_is_return_per_month = mean_is_matched / train_months
        oos_pnl_matched = sum(
            float(fr.oos_trades["pnl"].sum())
            for fr in matched
            if not fr.oos_trades.empty and "pnl" in fr.oos_trades.columns
        )
        oos_return_per_month = (oos_pnl_matched / initial_capital) / (len(matched) * test_months)
        degradation = return_degradation(oos_return_per_month, mean_is_return_per_month)

    # Stitched baselines (design §3), over the folds where the selected config AND every
    # requested baseline ran, so each series spans the same windows. "Random draw k" is
    # each fold's k-th random config stitched together — a random pick every fold, the
    # fair comparison for a process that re-selects every fold.
    bl_matched = [fr for fr in fold_results
                  if fr.oos_error is None and _baselines_complete(fr, baselines)]
    st_pct = st_va_rand = st_va_def = None
    if baselines and bl_matched:
        st_sel = _oos_score(_stitch([fr.oos_trades for fr in bl_matched]),
                            objective_name, initial_capital)
        if "random" in baselines:
            k_draws = min(len(fr.baseline_random_oos) for fr in bl_matched)
            st_rand = [_oos_score(_stitch([fr.baseline_random_oos[k] for fr in bl_matched]),
                                  objective_name, initial_capital) for k in range(k_draws)]
            st_pct = _percentile(st_sel, st_rand)
            st_va_rand = _value_add(st_sel, st_rand)
        if "default" in baselines:
            st_def = _oos_score(_stitch([fr.baseline_default_oos for fr in bl_matched]),
                                objective_name, initial_capital)
            st_va_def = _value_add(st_sel, [st_def])

    # Pair folds whose train windows don't overlap: overlapping ones share data, so
    # even noise picks would look stable (see wfa/stability.py).
    churn_lag = math.ceil(train_months / test_months)
    stability = pick_stability({fr.fold.index: fr.best_params for fr in fold_results},
                               schema, lag=churn_lag)

    return WFAResult(
        bot_name=adapter.bot_name,
        objective=objective_name,
        search_method=search_method,
        train_months=train_months,
        test_months=test_months,
        folds=fold_results,
        stitched_trades=stitched_trades,
        stitched_metrics=stitched_metrics,
        mean_is_return=mean_is_return,
        degradation=degradation,
        seed=seed,
        n_folds_generated=len(folds),
        n_failed_folds=n_failed_folds,
        n_degradation_unavailable=n_degradation_unavailable,
        n_trials_total=n_trials_total,
        mean_is_return_per_month=mean_is_return_per_month,
        oos_return_per_month=oos_return_per_month,
        window_check=window_check,
        n_is_entries_outside=_sum_known(fr.n_is_entries_outside for fr in fold_results),
        n_oos_entries_outside=_sum_known(fr.n_oos_entries_outside for fr in fold_results),
        n_is_exits_after_test_start=_sum_known(
            fr.n_is_exits_after_test_start for fr in fold_results),
        baselines=baselines,
        baseline_k=baseline_k,
        n_baseline_errors=sum(fr.n_baseline_errors for fr in fold_results),
        n_baseline_matched_folds=len(bl_matched) if baselines else 0,
        selection_percentile=st_pct,
        value_add_vs_random=st_va_rand,
        value_add_vs_default=st_va_def,
        purge_days=purge_days,
        purge_auto=purge_auto,
        param_churn=stability["churn"],
        param_churn_lag=stability["lag"],
        param_churn_n_pairs=stability["n_pairs"],
        param_churn_by_param=stability["churn_by_param"],
        grid_edge_share_by_param=stability["edge_share_by_param"],
        trade_rules=tuple(rules),
        rule_violations=({name: {side: _sum_known(
                              (getattr(fr, f"rule_violations_{side}") or {}).get(name)
                              for fr in fold_results) for side in ("is", "oos")}
                          for name in rules} if rules else None),
        n_oos_open_trades=_sum_known(fr.n_oos_open for fr in fold_results),
        n_oos_exits_at_data_end=_sum_known(fr.n_oos_exit_at_data_end for fr in fold_results),
    )


def measure_purge_days(adapter: BacktestAdapter) -> int:
    """The embargo a strategy needs, measured rather than chosen (design §5).

    Runs the adapter's default config once over its full data_range() and returns the
    p95 of exit_time - entry_time in calendar days, rounded up. An IS trade entering
    before train_end = test_start - purge can then exit inside the OOS window only if
    it holds longer than 95% of trades; §1's n_is_exits_after_test_start counts any
    that do. Raises ValueError when the holding time cannot be measured — "auto" never
    falls back to 0 silently.
    """
    default_params = {name: spec["default"] for name, spec in adapter.param_schema().items()}
    start, end = adapter.data_range()
    trades = adapter.run(default_params, start, end)
    if trades is None or trades.empty or not {"entry_time", "exit_time"} <= set(trades.columns):
        raise ValueError("purge_days='auto' needs the default config to produce trades "
                         "with entry_time and exit_time; pass an explicit purge_days")
    entry, exit_ = _as_utc(trades["entry_time"]), _as_utc(trades["exit_time"])
    if entry is None or exit_ is None:
        raise ValueError("purge_days='auto': entry_time/exit_time are not parseable timestamps")
    hold_p95 = ((exit_ - entry).dt.total_seconds() / 86_400).quantile(0.95)
    if not math.isfinite(hold_p95):
        raise ValueError("purge_days='auto': no trade has both an entry_time and an exit_time")
    return max(0, math.ceil(hold_p95))


# ── helpers ───────────────────────────────────────────────────────────────────

def _build_equity_list(trades: pd.DataFrame, initial_capital: float) -> list[float]:
    if trades.empty or "pnl" not in trades.columns:
        return [initial_capital]
    eq = [initial_capital]
    for pnl in trades["pnl"]:
        eq.append(eq[-1] + float(pnl))
    return eq


def _total_return(equity: list[float]) -> float:
    if len(equity) < 2 or equity[0] <= 0:
        return float("-inf")
    return (equity[-1] - equity[0]) / equity[0]


# ── fold-window checks (design §1) ───────────────────────────────────────────

def _utc(ts) -> pd.Timestamp:
    """A window bound as a tz-aware UTC Timestamp (naive bounds are taken as UTC)."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _as_utc(col: pd.Series) -> pd.Series | None:
    """Parse a timestamp column as UTC (naive values are taken as UTC). None if unparseable."""
    try:
        return pd.to_datetime(col, utc=True)
    except (ValueError, TypeError) as exc:
        logger.warning("window check: unparseable timestamps (%s) — reported as unavailable", exc)
        return None


def _entries_outside(trades: pd.DataFrame | None, start: datetime, end: datetime) -> int | None:
    """Trades whose entry_time falls outside [start, end). None = cannot be checked."""
    if trades is None or trades.empty:
        return 0
    if "entry_time" not in trades.columns:
        return None
    t = _as_utc(trades["entry_time"])
    if t is None:
        return None
    return int(((t < _utc(start)) | (t >= _utc(end))).sum())


def _exits_at_or_after(trades: pd.DataFrame | None, when: datetime) -> int | None:
    """Trades whose exit_time is at/after `when`. None = cannot be checked."""
    if trades is None or trades.empty:
        return 0
    if "exit_time" not in trades.columns:
        return None
    t = _as_utc(trades["exit_time"])
    if t is None:
        return None
    return int((t >= _utc(when)).sum())


def _add_known(a: int | None, b: int | None) -> int | None:
    """Running total that becomes None (unavailable) as soon as any part is unavailable."""
    return None if a is None or b is None else a + b


def _sum_known(values) -> int | None:
    """Sum of the available counts; None only when none are available."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


# ── trade rules and unresolved trades ────────────────────────────────────────

def _trade_rules(adapter: BacktestAdapter) -> dict:
    """The adapter's optional `trade_rules() -> {name: rule}`, where `rule(trades)` returns
    one bool per trade (True = the trade obeys it), e.g. a maximum holding time.

    The engine CHECKS rules on the selected config's IS and OOS trades; it never filters
    with them. A rule used only to drop configs in-sample is not enforced out-of-sample:
    enforce it in the strategy's execution (e.g. a forced exit) and declare it here, so
    the run shows it held OOS.
    """
    get = getattr(adapter, "trade_rules", None)
    rules = get() if callable(get) else {}
    if not isinstance(rules, dict) or not all(callable(r) for r in rules.values()):
        raise TypeError("adapter.trade_rules() must return {name: callable(trades) -> bools}")
    return rules


def _rule_violations(rules: dict, trades: pd.DataFrame | None) -> dict[str, int]:
    """Per rule, how many trades break it. A rule that raises or returns the wrong
    length fails the run: a broken check must not read as a clean one."""
    if trades is None or trades.empty:
        return {name: 0 for name in rules}
    out = {}
    for name, rule in rules.items():
        try:
            ok = pd.Series(rule(trades)).astype(bool).to_numpy()
        except Exception as exc:
            raise ValueError(f"trade rule {name!r} raised on {len(trades)} trades: {exc}") from exc
        if len(ok) != len(trades):
            raise ValueError(f"trade rule {name!r} returned {len(ok)} values for {len(trades)} trades")
        out[name] = int((~ok).sum())
    return out


def _unresolved(trades: pd.DataFrame | None, data_end: datetime) -> tuple[int | None, int | None]:
    """(still open, exited at/after the data's last bar) among OOS trades.

    Both kinds carry a P&L that is a mark, not an outcome: an open trade has no exit, and
    an exit at the last bar is usually a forced close because the data ran out.
    (None, None) = no parseable exit_time to check.
    """
    if trades is None or trades.empty:
        return 0, 0
    if "exit_time" not in trades.columns:
        return None, None
    exits = _as_utc(trades["exit_time"])
    if exits is None:
        return None, None
    is_open = exits.isna().to_numpy()
    if "status" in trades.columns:
        is_open = is_open | trades["status"].astype(str).str.strip().str.lower().eq("open").to_numpy()
    return int(is_open.sum()), int((exits >= _utc(data_end)).sum())


# ── same-fold baselines (design §3) ──────────────────────────────────────────

def _run_baseline(adapter: BacktestAdapter, params: dict, fold: Fold) -> tuple[pd.DataFrame | None, int]:
    """One baseline config on the fold's OOS window -> (trades, n_errors). A raising
    baseline is recorded (None, 1) — it never touches the fold's own result."""
    try:
        return adapter.run(params, fold.test_start, fold.test_end), 0
    except Exception as exc:
        logger.warning("Baseline run failed (fold %d, params %s): %s", fold.index, params, exc)
        return None, 1


def _oos_score(trades: pd.DataFrame | None, objective_name: str, initial_capital: float) -> float:
    """The run's objective on an OOS trade set, with no min-trades gate so the selected
    config and every baseline are scored the same way. NaN = no trades to score."""
    if trades is None:
        return float("nan")
    score = compute_objective(objective_name, trades,
                              _build_equity_list(trades, initial_capital), min_trades=0)
    return float("nan") if score is None else float(score)


def _percentile(value: float, others: list[float]) -> float | None:
    """Percent of `others` that `value` beats, ties counting half (0-100). None if unscorable."""
    vals = [o for o in others if not math.isnan(o)]
    if math.isnan(value) or not vals:
        return None
    below = sum(o < value for o in vals)
    ties = sum(o == value for o in vals)
    return 100.0 * (below + 0.5 * ties) / len(vals)


def _value_add(value: float, others: list[float]) -> float | None:
    """`value` minus the median of the finite `others`; None if either side is unscorable."""
    finite = sorted(o for o in others if math.isfinite(o))
    if not math.isfinite(value) or not finite:
        return None
    mid = len(finite) // 2
    median = finite[mid] if len(finite) % 2 else (finite[mid - 1] + finite[mid]) / 2
    return value - median


def _stitch(parts: list) -> pd.DataFrame:
    """Concatenate trade sets in exit order — the same ordering the selected series uses."""
    frames = [p for p in parts if p is not None and not p.empty]
    if not frames:
        return pd.DataFrame(columns=["pnl"])
    out = pd.concat(frames, ignore_index=True)
    if "exit_time" in out.columns:
        out = out.sort_values("exit_time").reset_index(drop=True)
    return out


def _baselines_complete(fr: FoldResult, baselines: tuple) -> bool:
    """True when every requested baseline ran for this fold."""
    if "default" in baselines and fr.baseline_default_oos is None:
        return False
    if "random" in baselines and (not fr.baseline_random_oos
                                  or any(t is None for t in fr.baseline_random_oos)):
        return False
    return bool(baselines)
