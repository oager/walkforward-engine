#!/usr/bin/env python3
"""Did the change between two WFA runs help? Paired, matched-fold comparison.

    python scripts/compare_runs.py runs/before/ runs/after/ [--json report.json]

Both directories come from scripts/run_wfa.py --out. See wfa/compare.py for the method.
Exit 0 = compared, 2 = NOT COMPARABLE, 1 = a run directory is missing files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from wfa.compare import compare_runs  # noqa: E402

ALPHA = 0.05


def _test_line(t: dict) -> str:
    return (f"B - A {t['mean_diff_per_fold']:+,.2f}/fold ({t['mean_diff_per_month']:+,.2f}/month), "
            f"B ahead {t['b_ahead']}/{t['n_folds']}, A ahead {t['a_ahead']}, "
            f"p={t['p_two_sided']:.3f}")


def render(r: dict) -> str:
    lines = [f"A: {r['a']}", f"B: {r['b']}", ""]
    if r["same_setup"]:
        lines.append("Setup: identical stamps — any gap is a change the stamp can't see "
                     "(e.g. an adapter constructor argument) or run-to-run noise.")
    else:
        lines.append(f"Setup differences ({len(r['setup_diff'])}):")
        lines += [f"  - {d}" for d in r["setup_diff"][:15]]
        if len(r["setup_diff"]) > 15:
            lines.append(f"  … +{len(r['setup_diff']) - 15} more")
    lines.append(f"Folds: A {r['n_folds_a']} completed, B {r['n_folds_b']}, "
                 f"{r['n_matched_folds']} OOS windows in both (only those are compared)")
    if not r["comparable"]:
        lines.append("NOT COMPARABLE: " + " | ".join(r["not_comparable_reasons"]))
        return "\n".join(lines)

    if r["per_symbol"]:
        lines.append("Per symbol:")
        lines += [f"  {sym:<12} {_test_line(t)}" for sym, t in r["per_symbol"].items()]
    pooled = r["pooled"]
    lines.append(("Pooled (information): " if r["per_symbol"] else "Result: ") + _test_line(pooled))
    if pooled["min_possible_p"] > ALPHA:
        lines.append(f"Verdict: UNDERPOWERED — with {pooled['n_folds']} folds "
                     f"(block {pooled['block_len']}) p can't go below {pooled['min_possible_p']:.3f}")
    elif pooled["p_two_sided"] <= ALPHA:
        lines.append(f"Verdict: B {'AHEAD of' if pooled['mean_diff_per_fold'] > 0 else 'BEHIND'} "
                     f"A beyond noise (p <= {ALPHA})")
    else:
        lines.append(f"Verdict: indistinguishable from noise (p > {ALPHA})")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_a", help="baseline run directory (run_wfa.py --out)")
    p.add_argument("run_b", help="changed run directory")
    p.add_argument("--n-null", type=int, default=10_000, help="sign-flip draws (default 10000)")
    p.add_argument("--block-len", type=int, default=None,
                   help="folds per sign-flip block (default ceil(n ** 1/3))")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-data-change", action="store_true",
                   help="compare even though the data snapshot differs (the gap then mixes both)")
    p.add_argument("--json", metavar="PATH", default=None, help="also write the report as JSON")
    args = p.parse_args()

    try:
        report = compare_runs(args.run_a, args.run_b, n_null=args.n_null,
                              block_len=args.block_len, seed=args.seed,
                              allow_data_change=args.allow_data_change)
    except FileNotFoundError as exc:
        print(f"compare_runs: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(render(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["comparable"] else 2)


if __name__ == "__main__":
    main()
