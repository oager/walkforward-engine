#!/usr/bin/env python3
"""Headless CLI runner for Walk-Forward Analysis.

Usage:
    python scripts/run_wfa.py --bot mybot --objective sortino \
        --search random --budget 100 --train-mo 18 --test-mo 6 \
        --seed 42 --out runs/mybot_v1/
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from wfa import manifest as mf
from wfa.compare import OOS_TRADES_FILE
from wfa.registry import load_adapter
from wfa.runner import run_wfa

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_wfa")


def _purge_days_arg(value: str) -> int | str:
    """--purge-days: a non-negative int, or 'auto' (measured, design §5)."""
    if value == "auto":
        return value
    try:
        days = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0 or 'auto', got {value!r}")
    if days < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {days}")
    return days


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WFA headless runner")
    p.add_argument("--bot", required=True, help="Bot name from ~/.wfa/config.toml")
    p.add_argument("--objective", default=None, help="Objective (default: adapter default)")
    p.add_argument("--search", default="random", choices=["random", "grid", "optuna"])
    p.add_argument("--budget", type=int, default=100, help="Trials per fold (random/optuna)")
    p.add_argument("--train-mo", type=int, default=None)
    p.add_argument("--test-mo", type=int, default=None)
    p.add_argument("--min-trades", type=int, default=10)
    p.add_argument("--purge-days", type=_purge_days_arg, default=0, help="Embargo days trimmed off each fold's train end (IS->OOS leakage guard). Default 0 = off. 'auto' = p95 holding time of the default config, measured.")
    p.add_argument("--window-check", default="warn", choices=["warn", "error", "off"],
                   help="Fold-window check: trades must enter inside their window and IS-best trades "
                        "must not exit inside the OOS window. warn=record+log (default), "
                        "error=also fail the fold, off=skip.")
    p.add_argument("--baselines", default="default,random",
                   help="Same-fold baselines scored on each OOS window: comma list of "
                        "'default' (adapter ParamSpec defaults) and/or 'random' (K random configs), "
                        "or 'none'. Answers 'is the optimiser adding anything?'.")
    p.add_argument("--baseline-k", type=int, default=20,
                   help="Random baseline configs per fold (capped at the grid size).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--out", type=str, default=None,
                   help="Output directory for wfa_result.json and manifest.json")
    # Run manifest + registration (design §4).
    p.add_argument("--write-stamp", metavar="NAME", default=None,
                   help="Write registrations/NAME.json from these arguments and EXIT without "
                        "running. Commit it before the read it pre-registers.")
    p.add_argument("--register", metavar="NAME", default=None,
                   help="Check this run against registrations/NAME.json: REGISTERED (appended "
                        "to the ledger) or EXPLORATORY (differences printed). Never changes exit status.")
    p.add_argument("--allow-engine-drift", action="store_true",
                   help="Registration ignores the engine's git sha / uncommitted changes.")
    p.add_argument("--registry-dir", default=str(REPO_ROOT / mf.REGISTRY_DIRNAME),
                   help="Where stamps and ledger.jsonl live (default: <repo>/registrations).")
    return p.parse_args()


def _json_safe(obj: object) -> object:
    """Replace non-finite floats with None so the emitted JSON is strictly valid.

    json.dumps would otherwise emit -Infinity/NaN, which is invalid JSON and
    breaks strict downstream parsers (jq, JS JSON.parse). A null + the fold's
    is_error/oos_error field keeps failures distinguishable from data.
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _window_line(result) -> str:
    """One-line fold-window summary. "warn" never changes exit status — "error" fails
    the fold instead, which the n_failed_folds guard below already turns INCONCLUSIVE."""
    if result.window_check == "off":
        return "off"
    counts = (result.n_oos_entries_outside, result.n_is_entries_outside,
              result.n_is_exits_after_test_start)
    if all(c is None for c in counts):
        return (f"{result.window_check} — NOT AVAILABLE for {result.bot_name} "
                "(trades carry no entry_time/exit_time)")
    def fmt(c: int | None) -> str:
        return "n/a" if c is None else str(c)

    line = (f"{result.window_check} — OOS entries outside window: {fmt(counts[0])} · "
            f"IS entries outside window: {fmt(counts[1])} · "
            f"IS-best exits inside OOS window: {fmt(counts[2])}")
    if counts[2]:
        line += "  (raise --purge-days, or --purge-days auto)"
    return line


def _baseline_line(result) -> str:
    """One-line same-fold baseline summary (design §3). Informational — never gates."""
    if not result.baselines:
        return "off"
    if not result.n_baseline_matched_folds:
        return (f"{','.join(result.baselines)} — no fold where the selected config and every "
                f"baseline ran ({result.n_baseline_errors} baseline error(s))")

    def num(v: float | None, fmt: str) -> str:
        return "n/a" if v is None else format(v, fmt)

    line = (f"{result.n_baseline_matched_folds} matched fold(s) — "
            f"selection percentile vs random: {num(result.selection_percentile, '.0f')} · "
            f"value add vs random: {num(result.value_add_vs_random, '+.3f')} · "
            f"vs default: {num(result.value_add_vs_default, '+.3f')}")
    if result.value_add_vs_default is not None and result.value_add_vs_default < 0:
        line += "  (optimiser underperforms the default — fitting noise?)"
    if result.n_baseline_errors:
        line += f"  [{result.n_baseline_errors} baseline error(s)]"
    return line


def _churn_line(result) -> str:
    """Pick stability across folds (wfa/stability.py). Informational — never gates."""
    if result.param_churn is None:
        return (f"n/a (no fold pair {result.param_churn_lag} apart, "
                "or no param with 2+ choices)")
    line = (f"{result.param_churn:.2f}  (0 = same pick every fold, ~1 = as scattered as random; "
            f"{result.param_churn_n_pairs} fold pairs {result.param_churn_lag} apart)")
    by = result.param_churn_by_param or {}
    if len(by) > 1:
        line += " · " + ", ".join(f"{k} {v:.2f}" for k, v in by.items())
    edges = {k: v for k, v in (result.grid_edge_share_by_param or {}).items() if v >= 0.5}
    if edges:
        line += " · picks at grid edge: " + ", ".join(f"{k} {v:.0%}" for k, v in edges.items())
    return line


def _rules_line(result) -> str:
    """Trade rules declared by the adapter: violations by the selected config, IS vs OOS."""
    if not result.rule_violations:
        return "none declared (optional adapter.trade_rules())"
    n_oos = len(result.stitched_trades)
    parts = []
    for name, v in result.rule_violations.items():
        part = f"{name} IS {v['is'] if v['is'] is not None else 'n/a'} · OOS {v['oos'] if v['oos'] is not None else 'n/a'}"
        if v["oos"] and n_oos:
            part += f" of {n_oos} ({v['oos'] / n_oos:.1%})"
        if v["oos"] and v["is"] == 0:
            part += " — held in-sample only: selected for, not enforced"
        parts.append(part)
    return "; ".join(parts)


def _open_line(result) -> str:
    """OOS trades whose P&L is a mark, not an outcome."""
    if result.n_oos_open_trades is None:
        return "n/a (trades carry no exit_time)"
    line = (f"still open {result.n_oos_open_trades} · "
            f"closed at the data's last bar {result.n_oos_exits_at_data_end}")
    if result.n_oos_open_trades or result.n_oos_exits_at_data_end:
        line += "  (their P&L is a mark, not an outcome)"
    return line


def _registration_line(registration: dict) -> str:
    """One-line registration summary (design §4). Informational — never changes exit status."""
    if not registration.get("requested"):
        return "not requested (use --register NAME to count this run as a pre-registered read)"
    name = registration["name"]
    if registration["status"] == "REGISTERED":
        led = registration.get("ledger", {})
        return (f"REGISTERED as {name} — read #{led.get('n_reads')}, "
                f"{led.get('n_trials_total')} IS trials across all reads (DSR trials)")
    reasons = registration["reasons"]
    shown = "; ".join(reasons[:3]) + (f"; +{len(reasons) - 3} more" if len(reasons) > 3 else "")
    return f"EXPLORATORY vs {name} — {shown}"


def main() -> None:
    args = _parse_args()

    adapter = load_adapter(args.bot)
    logger.info("Loaded adapter: %s", adapter.bot_name)
    baselines = tuple(b for b in args.baselines.split(",") if b and b != "none")

    # The stamp is built BEFORE the run: it records what was committed to, not what happened.
    stamp = mf.build_stamp(
        adapter, train_months=args.train_mo, test_months=args.test_mo,
        objective_name=args.objective, search_method=args.search, search_budget=args.budget,
        min_trades_per_fold=args.min_trades, seed=args.seed, initial_capital=args.capital,
        purge_days=args.purge_days, window_check=args.window_check, baselines=baselines,
        baseline_k=args.baseline_k, engine_root=REPO_ROOT,
    )
    if args.write_stamp:
        try:
            path = mf.write_stamp(stamp, args.registry_dir, args.write_stamp)
        except (FileExistsError, ValueError) as exc:
            print(f"--write-stamp refused: {exc}", file=sys.stderr)
            raise SystemExit(1)
        print(f"Stamp written: {path}  (sha256 {mf.stamp_digest(stamp)[:12]})\n"
              f"Commit it, then run with --register {args.write_stamp} and the same arguments.")
        return
    started_utc = mf.now_utc()

    result = run_wfa(
        adapter=adapter,
        train_months=args.train_mo,
        test_months=args.test_mo,
        objective_name=args.objective,
        search_method=args.search,
        search_budget=args.budget,
        min_trades_per_fold=args.min_trades,
        seed=args.seed,
        initial_capital=args.capital,
        purge_days=args.purge_days,
        window_check=args.window_check,
        baselines=baselines,
        baseline_k=args.baseline_k,
    )

    m = result.stitched_metrics
    n_generated = result.n_folds_generated
    n_survived = len(result.folds)
    n_skipped = n_generated - n_survived
    n_failed = result.n_failed_folds

    # Inconclusive-run detection (fail-loud): zero evidence or partial/broken
    # runs must never exit 0 looking like a clean verdict.
    inconclusive: list[str] = []
    if n_survived == 0:
        inconclusive.append("zero folds survived — every fold was skipped/gated out")
    if m.n_trades == 0:
        inconclusive.append("stitched OOS contains 0 trades — zero evidence either way")
    if n_failed > 0:
        inconclusive.append(
            f"{n_failed}/{n_survived} folds FAILED (OOS blind test raised — lost evidence)"
        )
    if n_generated > 0 and n_skipped / n_generated > 0.30:
        inconclusive.append(
            f"{n_skipped}/{n_generated} generated folds were skipped (>30% attrition)"
        )
    status = "INCONCLUSIVE" if inconclusive else "OK"

    # Run manifest + registration (design §4). An inconclusive REGISTERED read is still
    # ledgered: it was a real attempt at the question, and DSR's trial count must see it.
    run_info = {
        "started_utc": started_utc,
        "finished_utc": mf.now_utc(),
        "status": status,
        "n_folds_generated": n_generated,
        "n_folds": n_survived,
        "n_failed_folds": n_failed,
        "n_trials_total": result.n_trials_total,
        "n_trades": int(m.n_trades),
        "total_return": m.total_return,
        "sortino": m.sortino,
    }
    registration: dict = {"requested": False}
    if args.register:
        reg_status, reasons = mf.registration_status(
            stamp, args.registry_dir, args.register, allow_engine_drift=args.allow_engine_drift)
        registration = {"requested": True, "name": args.register, "status": reg_status,
                        "reasons": reasons, "allow_engine_drift": args.allow_engine_drift}
        if reg_status == "REGISTERED":
            mf.append_ledger(args.registry_dir, args.register, stamp, run_info)
            registration["ledger"] = mf.ledger_summary(args.registry_dir, args.register)

    # Summary
    print("\n" + "=" * 60)
    print(f"WFA complete: {result.bot_name}")
    print(f"  Folds:         {n_survived} survived / {n_generated} generated"
          f"  ({n_skipped} skipped, {n_failed} failed)")
    print(f"  OOS trades:    {len(result.stitched_trades)}")
    print(f"  OOS return:    {m.total_return * 100:.2f}%")
    if m.sortino is not None:
        print(f"  OOS Sortino:   {m.sortino:.3f}")
    if m.calmar is not None:
        print(f"  OOS Calmar:    {m.calmar:.3f}")
    print(f"  OOS Max DD:    {m.max_drawdown_pct * 100:.2f}%")
    if result.degradation is not None:
        print(f"  Degradation:   {result.degradation * 100:.1f}%  (per-month basis, matched folds)")
    n_deg_na = result.n_degradation_unavailable
    if n_deg_na > 0:
        print(f"  Note:          {n_deg_na} fold(s) had an IS re-run error (OOS valid) — "
              f"degradation computed on the remaining matched folds only")
    print(f"  Purge:         {result.purge_days} day(s)"
          + ("  (auto: p95 holding time)" if result.purge_auto else ""))
    print(f"  Window check:  {_window_line(result)}")
    print(f"  Baselines:     {_baseline_line(result)}")
    print(f"  Pick churn:    {_churn_line(result)}")
    print(f"  Trade rules:   {_rules_line(result)}")
    print(f"  Open trades:   {_open_line(result)}")
    print(f"  Stamp:         {mf.stamp_digest(stamp)[:12]}")
    print(f"  Registration:  {_registration_line(registration)}")
    print(f"  Status:        {status}")
    print("=" * 60)

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "wfa_result.json"

        data: dict = {
            "bot_name": result.bot_name,
            "objective": result.objective,
            "search_method": result.search_method,
            "train_months": result.train_months,
            "test_months": result.test_months,
            "seed": result.seed,
            "n_folds": len(result.folds),
            "mean_is_return": result.mean_is_return,
            "degradation": result.degradation,
            # Additive fields (2026-07): run health + degradation basis + DSR inputs.
            "status": status,
            "inconclusive_reasons": inconclusive,
            "n_folds_generated": n_generated,
            "n_folds_skipped": n_skipped,
            "n_folds_failed": n_failed,
            "n_folds_degradation_unavailable": n_deg_na,
            "search_budget": args.budget,
            "min_trades_per_fold": args.min_trades,
            "n_trials_total": result.n_trials_total,
            "degradation_basis": "per_month_matched_folds",
            "mean_is_return_per_month": result.mean_is_return_per_month,
            "oos_return_per_month": result.oos_return_per_month,
            # Fold-window check (design §1); counts are null when unavailable.
            "purge_days": result.purge_days,   # applied (design §5); the stamp keeps what was asked
            "purge_auto": result.purge_auto,
            "window_check": result.window_check,
            "n_is_entries_outside": result.n_is_entries_outside,
            "n_oos_entries_outside": result.n_oos_entries_outside,
            "n_is_exits_after_test_start": result.n_is_exits_after_test_start,
            # Same-fold baselines (design §3); informational, never gates.
            "baselines": list(result.baselines),
            "baseline_k": result.baseline_k,
            "n_baseline_errors": result.n_baseline_errors,
            "n_baseline_matched_folds": result.n_baseline_matched_folds,
            "selection_percentile": result.selection_percentile,
            "value_add_vs_random": result.value_add_vs_random,
            "value_add_vs_default": result.value_add_vs_default,
            # Pick stability across folds; informational, never gates.
            "param_churn": result.param_churn,
            "param_churn_lag": result.param_churn_lag,
            "param_churn_n_pairs": result.param_churn_n_pairs,
            "param_churn_by_param": result.param_churn_by_param,
            "grid_edge_share_by_param": result.grid_edge_share_by_param,
            # Trade rules (IS vs OOS violations) and unresolved OOS trades; report only.
            "rule_violations": result.rule_violations,
            "n_oos_open_trades": result.n_oos_open_trades,
            "n_oos_exits_at_data_end": result.n_oos_exits_at_data_end,
            # Run manifest + registration (design §4); full stamp in manifest.json.
            "stamp_sha256": mf.stamp_digest(stamp),
            "registration": registration,
            "summary": {
                "n_trades": m.n_trades,
                "total_return": m.total_return,
                "sharpe": m.sharpe,
                "sortino": m.sortino,
                "calmar": m.calmar,
                "max_drawdown_pct": m.max_drawdown_pct,
                "win_rate": m.win_rate,
                "profit_factor": m.profit_factor,
            },
            "folds": [
                {
                    "fold": fr.fold.index,
                    "train_start": str(fr.fold.train_start.date()),
                    "train_end": str(fr.fold.train_end.date()),
                    "test_start": str(fr.fold.test_start.date()),
                    "test_end": str(fr.fold.test_end.date()),
                    "best_params": fr.best_params,
                    "is_objective": fr.is_objective,
                    "is_return": fr.is_return,
                    "oos_n_trades": fr.oos_n_trades,
                    "n_trials": fr.n_trials,
                    "is_error": fr.is_error,
                    "oos_error": fr.oos_error,
                    "n_is_entries_outside": fr.n_is_entries_outside,
                    "n_oos_entries_outside": fr.n_oos_entries_outside,
                    "n_is_exits_after_test_start": fr.n_is_exits_after_test_start,
                    "selection_percentile": fr.selection_percentile,
                    "value_add_vs_random": fr.value_add_vs_random,
                    "value_add_vs_default": fr.value_add_vs_default,
                    "rule_violations_is": fr.rule_violations_is,
                    "rule_violations_oos": fr.rule_violations_oos,
                    "n_oos_open": fr.n_oos_open,
                    "n_oos_exit_at_data_end": fr.n_oos_exit_at_data_end,
                }
                for fr in result.folds
            ],
        }

        out_path.write_text(
            json.dumps(_json_safe(data), indent=2, default=str, allow_nan=False)
        )
        logger.info("Saved to %s", out_path)
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(mf.build_manifest(stamp, run_info, registration),
                                            indent=2, sort_keys=True, allow_nan=False))
        logger.info("Saved to %s", manifest_path)
        # Each completed fold's selected OOS trades, tagged with the fold — what
        # scripts/compare_runs.py pairs between two runs.
        trades_path = out_dir / OOS_TRADES_FILE
        parts = [fr.oos_trades.assign(fold=fr.fold.index) for fr in result.folds
                 if fr.oos_error is None and not fr.oos_trades.empty]
        (pd.concat(parts, ignore_index=True) if parts
         else pd.DataFrame(columns=["fold", "pnl"])).to_csv(trades_path, index=False)
        logger.info("Saved to %s", trades_path)

    # Inconclusive guard: a run with zero stitched evidence, failed folds, or
    # mass fold-skips (most commonly the real-CVD coverage gate raising
    # DataQualityError per symbol) must NOT exit 0 looking like a clean verdict.
    if inconclusive:
        bar = "!" * 60
        lines = "".join(f"  - {r}\n" for r in inconclusive)
        remediation = ""
        if n_survived == 0 or n_skipped > 0:
            remediation = (
                f"Most likely cause: {result.bot_name}'s adapter data-quality gate "
                "rejected folds — check the adapter's backtest data coverage/date range.\n"
                "If your adapter enforces a data-coverage gate, refresh the underlying "
                "market data for the requested window before re-running."
                "scripts/merge_cvd_sources.py into data/ohlc/{BTC,ETH}_real_cvd.csv — "
                "then re-run.\n"
            )
        print(
            f"\n{bar}\n"
            "WFA INCONCLUSIVE — DO NOT USE THIS RUN AS A GO/NO-GO VERDICT\n"
            f"{lines}{remediation}{bar}",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
