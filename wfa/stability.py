"""Pick stability across folds: churn and grid-edge share.

Each fold picks its own best params. If folds pick far-apart points of the grid, the
search is fitting noise, however good the stitched OOS looks.

churn = mean distance between the picks of fold i and fold i + lag
        / expected distance between two uniform random picks from the same grid
  ~0 = the same pick every fold; ~1 = as scattered as random picks; >1 = worse.

`lag` must make the two folds' TRAIN windows disjoint: ceil(train_months / test_months)
for rolling folds. Consecutive folds share most of their training data (12/3 months:
75%), so even pure noise picks look stable at lag 1 — measured on the §6 KnownEdgeAdapter,
20 seeds: noise churned 0.57 at lag 1 and 0.95 at lag 4; a planted edge 0.20 and 0.33.

Distance is averaged over the live axes (params with >= 2 choices). An ordered axis
(type int/float) scores |i - j| / (k - 1) on its choice indices; a categorical axis
scores 0 if equal, else 1. The random-pair expectation is exact, not sampled:
E|i - j| / (k - 1) = (k + 1) / (3k) for an ordered axis, 1 - 1/k for a categorical one.

grid-edge share = per ordered axis with >= 3 choices, the fraction of picks at its
first or last choice. A uniform pick lands there 2/k of the time; a much higher
share usually means the grid is too narrow, or a filter is being switched off.

Informational: nothing here changes a verdict.
"""
from __future__ import annotations

ORDERED_TYPES = ("int", "float")


def _expected_random(k: int, ordered: bool) -> float:
    return (k + 1) / (3 * k) if ordered else 1 - 1 / k


def pick_stability(picks: dict[int, dict], schema: dict, lag: int = 1) -> dict:
    """Churn and grid-edge share for per-fold picks, keyed by fold index.

    Pairs fold i with fold i + lag where both have a pick (skipped folds leave gaps).
    Returns {"churn", "churn_by_param", "edge_share_by_param", "lag", "n_pairs"}.
    churn is None with no pair or no live axis; an axis whose picks are not all among
    its choices is left out (its distance can't be placed on the grid).
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    pairs = [(i, i + lag) for i in sorted(picks) if i + lag in picks]
    out: dict = {"churn": None, "churn_by_param": {}, "edge_share_by_param": {},
                 "lag": lag, "n_pairs": len(pairs)}
    axes = []  # (name, ordered, k, {fold: choice index})
    for name, spec in schema.items():
        choices = list(spec["choices"])
        k = len(choices)
        if k < 2:
            continue
        try:
            idx = {f: choices.index(p[name]) for f, p in picks.items()}
        except (KeyError, ValueError):
            continue
        axes.append((name, spec.get("type") in ORDERED_TYPES, k, idx))

    for name, ordered, k, idx in axes:
        if ordered and k >= 3 and idx:
            out["edge_share_by_param"][name] = sum(i in (0, k - 1) for i in idx.values()) / len(idx)

    if not pairs or not axes:
        return out

    def dist(ordered: bool, k: int, a: int, b: int) -> float:
        return abs(a - b) / (k - 1) if ordered else float(a != b)

    observed, expected = 0.0, 0.0
    for name, ordered, k, idx in axes:
        obs = sum(dist(ordered, k, idx[a], idx[b]) for a, b in pairs) / len(pairs)
        exp = _expected_random(k, ordered)
        out["churn_by_param"][name] = obs / exp
        observed += obs
        expected += exp
    out["churn"] = observed / expected
    return out
