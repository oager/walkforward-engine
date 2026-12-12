# Harness integrity controls — design

**Status:** built: §1–§6 (see the as-built notes under §5 and §6). Not built: §7, §8.
**Scope:** the engine core (`wfa/`, `scripts/run_wfa.py`). Strategy-agnostic by construction.
**Origin:** patterns in a separate walk-forward harness built for a single strategy. This doc lifts only the parts that validate the **harness** rather than a strategy, and
restates them against this engine's `BacktestAdapter` contract so any adapter can use them.

---

## 0. Why, and the one principle

Today the engine can tell you whether a strategy's out-of-sample results pass a bar (PSR, survival gate, DSR/PBO,
Monte Carlo P(ruin)). It cannot tell you whether **the pipeline that produced those results is trustworthy**. A
lookahead leak in an adapter, a fold boundary bug, or a gate that passes noise all produce confident, wrong verdicts,
and nothing in a normal run would flag them.

The controls below answer that second question. They check the harness, not the strategy, so they belong in the
engine as defaults. Every strategy then chooses its own **thresholds** — the same "options adapt per strategy" rule the
rest of the engine follows.

**The generality rule — every feature must meet one of these:**

1. **Contract-only.** It uses nothing beyond the existing `BacktestAdapter` contract: `param_schema()` (including
   each `ParamSpec.default`), `data_range()`, `recommended_windows()`, and `run(params, start, end)` returning a trades
   frame with at least `entry_time`, `exit_time` and `pnl`. It works for every adapter today with no adapter change.
2. **Opt-in capability.** It needs something the contract doesn't provide. The adapter then declares an optional
   method, the engine detects it with `hasattr`, and the report prints **`NOT AVAILABLE for <bot_name>`** when it's
   absent. A missing capability is never silently counted as a pass.

Every new `WFAResult` / `SurvivalVerdict` field is **additive with a default**, following the pattern already in
`runner.py` ("Additive fields (defaults keep old positional construction working)"). No existing call site changes.

| # | control | catches | rule | adapter change |
|---|---|---|---|---|
| 1 | Fold-window assertions | adapter lookahead / window leaks | contract-only | none |
| 2 | Gate null + sign-flip p-value | a gate that passes noise; non-normal P&L | contract-only | none |
| 3 | Same-fold baselines | an optimiser that adds nothing | contract-only | none |
| 4 | Run manifest + registration | tweak-until-it-passes; dishonest DSR trial counts | contract-only | none |
| 5 | Measured purge | an embargo chosen by guess | contract-only | none |
| 6 | Harness self-test (planted/null) | harness bugs in folds, stitching, metrics, gate | test-suite | none |
| 7 | Pipeline null on scrambled data | lookahead that no assertion can see | **opt-in** | one optional method |
| 8 | Block bootstrap | risk understated for clustered outcomes | contract-only | none |

---

## 1. Fold-window assertions

**What:** after every `adapter.run(...)` call in `run_wfa`, check the returned trades against the window requested.

- **OOS:** every trade must have `entry_time ∈ [test_start, test_end)`.
- **IS:** every trade must have `entry_time ∈ [train_start, train_end)`.
- **Leakage across the boundary:** count the IS-best trades with `exit_time ≥ test_start`. Any such trade means the
  in-sample selection saw P&L realised inside the out-of-sample window. This is exactly what `purge_days` exists to
  prevent (§5).

**Behaviour (a per-strategy option):** `window_check = "error" | "warn" | "off"`, default **`"warn"`**. Violation
counts are recorded on `FoldResult` (`n_oos_entries_outside`, `n_is_exits_after_test_start`). The survival report shows
them, and in `"error"` mode the fold is marked failed, the same way `oos_error` is today.

**Why a default and not an option:** a trade outside its window is never correct, whatever the strategy. The mode
controls only *how loudly* it fails.

**Generality notes:**
- Normalise every timestamp to tz-aware UTC before comparing (the contract says UTC; adapters vary in practice).
- Exits beyond `test_end` are **not** violations. Whether a trade may run past its window is adapter policy. They are
  reported as information, because the stitcher sorts by `exit_time`.
- An adapter that omits `entry_time` gets the check reported as `NOT AVAILABLE`, not skipped silently.

**Test:** a fixture adapter that emits one trade dated before `start` must produce a violation in `"warn"` and a failed
fold in `"error"`.

---

## 2. Gate null: sign-flip p-value and the gate's false-pass rate

**What:** a permutation test on the **stitched OOS trades** that answers two questions, with no adapter change:

- **"Is this edge distinguishable from noise with this P&L distribution?"** Randomly flip the sign of each trade's
  `pnl` (keeping its magnitude). That destroys any directional edge while keeping the distribution's fatness, skew and
  trade count. Repeat `n_null` times (default 2000) and recompute the chosen objective each time. The **p-value** is the
  fraction of flipped runs that score at least the real one.
- **"How often does *this gate* pass noise shaped like this?"** Run `evaluate_survival` on each flipped set. The
  fraction that PASS is the gate's **empirical false-pass rate for this strategy**.

**Block version (the default):** flip signs in blocks of consecutive trades so clustered wins and losses stay
clustered. The option is `null_block_len`, default `ceil(n ** (1/3))`. The engine can't know whether a strategy's
trades are serially dependent, so the default is the safe choice: blocks cost little power when trades are
independent and prevent an over-confident p when they aren't. Set `null_block_len=1` for the plain sign-flip.

**Why it matters when PSR already exists:** PSR assumes the returns are well described by their first four moments.
A sign-flip test assumes only symmetry under the null. Options P&L, rare-event strategies and small-n strategies are
exactly where those two disagree. When they do, report both — don't pick the friendlier one.

**New fields:** `SurvivalVerdict.null_p` and `SurvivalVerdict.null_false_pass_rate`, plus a filter
`FilterResult("null_p", null_p <= t.max_null_p, ...)` controlled by a new `SurvivalThresholds.max_null_p`
(default `None` = report only). Each strategy promotes it to gating when it's ready.

**Generality notes:** it needs only `pnl`. It reuses `wfa/objectives.py` for the statistic, so it follows whichever
objective the adapter chose. It is deterministic given `seed`.

**Test:** on synthetic trades with mean 0, `null_p` is roughly uniform over seeds (a KS test against uniform,
p > 0.01). On trades with a strong planted mean, `null_p < 0.01`.

---

## 3. Same-fold baselines: is the optimiser adding anything?

**What:** for every fold, alongside the selected configuration, run two baselines **on the same OOS window**:

- **Default configuration:** `{name: spec["default"] for name, spec in schema.items()}`. Every adapter already
  declares a default for every parameter (`ParamSpec.default`), so this needs no adapter change. It stands for "what
  you'd run without optimising" — usually the incumbent.
- **Random configurations:** `K` draws (default 20) from the same `param_schema()` using the existing
  `wfa/search.py` `RandomSearch`, with a seed separate from the IS search. **They run OOS only**, with no IS search, so
  the cost is `K` OOS runs per fold rather than `K × search_budget`.

**Report, per fold and stitched:**
- `selection_percentile` — where the selected configuration's OOS objective falls among the random draws' OOS.
- `value_add_vs_random` — selected OOS minus the median random OOS.
- `value_add_vs_default` — selected OOS minus the default configuration's OOS.

**How to read it:**

| result | meaning |
|---|---|
| selected ≫ random, ≫ default | optimisation is doing real work |
| selected ≈ random, both good | the *search space* is profitable; the optimiser isn't picking anything special. Fine to deploy the default. |
| selected ≈ random, both poor | nothing here |
| selected < default | the optimiser is fitting noise — the per-fold config-switching trap |

This is the engine-level form of the question "does the selection process beat a default and a random pick?". It also makes the per-fold config-switching trap measurable instead of a warning in the
docs.

**Options:** `baselines = ("default", "random")` (either may be dropped), `baseline_k = 20`.

**Test:** with an adapter whose every configuration has identical expected P&L, `selection_percentile` averages
≈ 50 across seeds.

---

## 4. Run manifest and registration: registered vs exploratory

**What:** every run writes a `manifest.json` next to its results, and optionally checks it against a stamp that was
committed **before** the run.

**Manifest fields (all available today):**
- engine: `git rev-parse HEAD` for provenance, plus the git object ids of the engine's own code (`wfa/`,
  `scripts/run_wfa.py`) and a dirty flag for those paths. Registration compares the code ids, not HEAD —
  committing the stamp itself moves HEAD, and that must not make the registered read exploratory
- adapter: `bot_name`, `timeframe`, module path, and a hash of the adapter's source file
- data: `data_snapshot_path()` and a content hash (for a directory, a hash over sorted `(relpath, size, mtime)`),
  plus `data_range()`
- run: every `run_wfa` argument (windows, objective, search method and budget, `min_trades_per_fold`, seed,
  `purge_days`), plus `SurvivalThresholds`
- search effort: `n_trials_total` (already computed for DSR) and `n_folds_generated`
- timestamps: started and finished, UTC

**Registration (opt-in per run):** `run_wfa.py --register <name>` diffs the manifest against a committed
`registrations/<name>.json`, excluding volatile fields (timestamps, engine sha when `--allow-engine-drift` is given).

- **Empty diff → `REGISTERED`.** The result is appended to `registrations/ledger.jsonl` with its verdict.
- **Any diff → `EXPLORATORY`.** The diff is printed in the report and the result is not counted as a read.

**Why it matters:**
- It stops "adjust until it passes" from looking like a clean test, without banning exploration. Exploratory runs are
  labelled, not forbidden.
- **It gives DSR an honest trial count.** `deflated_sharpe_from_trade_sets(trials=...)` already warns that passing only
  the finalists understates the search and makes DSR too lenient. The ledger totals every registered read of the same
  question, and `n_trials_total` covers the search inside each one, so the honest `trials` is recorded rather than
  remembered.

**Generality notes:** all fields come from the contract or the engine. A strategy that never registers gets a manifest
and nothing else changes.

**Test:** two runs with identical arguments against a stamp give `REGISTERED` twice; changing one argument gives
`EXPLORATORY` with that argument named in the diff.

---

## 5. Measured purge instead of a chosen one

**What:** `purge_days` is wired (`29136f4`) but defaults to 0, and choosing it is guesswork. Measure the safe minimum
from the strategy's own trades:

- **Holding-time basis (contract-only):** run the default configuration once over the full `data_range()` and take the
  distribution of `exit_time − entry_time`. The recommended purge is the **p95 holding time in calendar days, rounded
  up**. The origin harness sized its embargo the same way — by measurement, not by choice (it measured when outcomes on
  nearby days stopped correlating).
- **Lookback basis (opt-in):** if the adapter defines `signal_lookback_days() -> int`, add it. An indicator that
  looks back 20 days reads data from before the train window, which matters for anchored or overlapping designs.
- **Direct check:** §1's `n_is_exits_after_test_start` measures the leak the purge exists to prevent, so the two
  confirm each other.

**Behaviour:** `purge_days="auto"` uses the measured value. An explicit integer below the measured value prints a
warning naming both numbers. `0` stays available for strategies that close every trade inside its bar.

**Test:** an adapter with a fixed 5-day hold gives `auto` ≥ 5, and `purge_days=0` gives a warning plus a non-zero
`n_is_exits_after_test_start`.

**As built (2026-12-07):** `auto` = the p95 holding time, rounded up; it fails loud when it can't be measured, and
`WFAResult.purge_days`/`purge_auto` record what was applied. Two parts were left out. (a) No warning for an explicit
integer below the measured value: that would add a full-history `adapter.run` to every run, and §1's
`n_is_exits_after_test_start` already reports that leak directly. (b) No `signal_lookback_days()`: every fold here
trains strictly before it tests, so an indicator's lookback reads past data and cannot leak; adding it would only
cost training days.

---

## 6. Harness self-test: planted and null (test suite)

**What:** a statistical extension of the existing `tests/test_runner_synthetic.py::SyntheticAdapter`. That adapter
is deterministic and always profitable, with no timestamps or noise, so it tests plumbing but can't measure whether
the gate detects a real edge or rejects a fake one. Add a `KnownEdgeAdapter`:

- trades with real `entry_time` / `exit_time` inside the requested window;
- per-trade `pnl ~ Normal(mu(params), sigma)`, with a heavy-tailed variant (Student-t, df 3) for fat-tail coverage;
- `mu` controlled by one parameter, so exactly one configuration has an edge.

**The two controls (run in CI):**
- **PLANTED:** one configuration has `mu > 0` at a size the engine should detect. The run must select it in most
  folds and pass survival.
- **NULL:** `mu = 0` for every configuration. The full pipeline — folds, search, stitching, survival — must PASS in at
  most `alpha` of seeds (e.g. ≤ 10 % over 50 seeds). A higher rate means the gate or the search-and-stitch process
  manufactures edges from noise, whatever the adapter.

**Why:** it tests the engine's own machinery end to end with a known answer, strategy-free. It is the cheapest way to
know the gate's real power and false-pass rate, rather than assuming the thresholds deliver what they say.

**As built (2026-12-07):** `tests/known_edge_adapter.py` + `tests/test_known_edge.py`, 5 arms, edge 0.15σ, daily
trades 2016–2022, 12/3-month folds, default `SurvivalThresholds` with the report-only null off (~4 s a run). Measured
with 20 PLANTED / 100 NULL seeds per tail type: PLANTED passes 18/20 (normal) and 17/20 (t3), and picks the planted arm in
85% / 82% of folds; NULL passes 2/100 and 3/100. At 0.10σ the power drops to 13/20 and 9/20. CI runs 8 PLANTED and
25 NULL seeds per tail type (~45 s). Loosening the gate (min PSR 0.5, no degradation or ruin cap) lets 13/25 NULL seeds
pass, which the test catches.

---

## 7. Pipeline null on scrambled data (opt-in)

**What:** §2 tests the gate, and §6 tests the engine. Neither can see a **lookahead inside an adapter**, for example
an indicator computed with future bars or a fill priced at a later bar. The one strategy-independent way to catch that
is to run the **whole WFA on data that cannot contain an edge**. A clean pipeline fails; a leaky pipeline passes,
because the leak supplies the edge.

**Capability (optional adapter method):**

```python
def with_null_data(self, seed: int) -> "BacktestAdapter":
    """Return a copy of this adapter that reads a scrambled snapshot:
    bar returns resampled i.i.d. from the real series (same distribution,
    no serial dependence), rebuilt into prices from the first real bar."""
```

**Engine side:** `run_wfa.py --pipeline-null N` runs the full WFA `N` times on `with_null_data(seed)` and reports the
pass rate. **Any pass rate materially above §6's NULL rate is a leak signal.** Adapters without the method report
`pipeline null: NOT AVAILABLE for <bot_name>`.

**Generality notes (why i.i.d. rather than block shuffling):**
- Block shuffling keeps within-block structure, so a strategy whose whole signal lives inside one block (intraday mean
  reversion inside a day block) would keep its edge and the "null" wouldn't be null. Bar-level i.i.d. resampling
  removes serial dependence of every kind.
- It does **not** remove cross-sectional or calendar structure. For a multi-asset or seasonality strategy the adapter
  should scramble those too, and the method's docstring must say what it destroys. The engine reports whatever the
  adapter declares.
- It helps an adapter to generate the scrambled snapshot once per seed and cache it, since full WFA runs are expensive.

---

## 8. Block bootstrap for Monte Carlo

**What:** `wfa/montecarlo.py` offers `reshuffle` (order only) and `bootstrap` (i.i.d. resampling). Both treat trades
as independent. For strategies whose outcomes cluster in regimes, i.i.d. resampling breaks the clusters and
**understates drawdown and ruin risk**.

**Add `method="block"`:** a stationary bootstrap (random block lengths with mean `L`, default `ceil(n ** (1/3))`) that
keeps runs of consecutive trades together. `SurvivalThresholds` gains `mc_method` (default unchanged, `"reshuffle"`),
so each strategy opts in.

**Test:** on a synthetic series with runs of losses, block P(ruin) ≥ i.i.d. P(ruin).

⚠️ `reshuffle` is a **risk** test (does the path sequence matter?), not an **edge** test — it keeps the edge
intact. §2 and §7 are the edge tests. Don't let the similar vocabulary blur the two.

---

## 9. Build order

Cheapest and most general first. Each step stands alone.

| step | work | adapter change |
|---|---|---|
| 1 | §1 fold-window assertions (`"warn"` default) | none |
| 2 | §2 sign-flip null + false-pass rate (report only) | none |
| 3 | §3 default + random baselines | none |
| 4 | §6 `KnownEdgeAdapter` PLANTED/NULL in CI | none |
| 5 | §4 manifest (always) + registration (opt-in) | none |
| 6 | §5 `purge_days="auto"` + warning | none |
| 7 | §8 block bootstrap | none |
| 8 | §7 pipeline null — then add `with_null_data` to each adapter that wants it | per adapter, opt-in |

Steps 1–7 need no adapter change and apply to every strategy the day they land.

## 10. Not adopted, deliberately

The origin harness also has features specific to its own strategy: a learned selector, an incumbent
preference, a gate for going live, a sampled candidate pool and its own label construction. It also walks a *selection process* day by day. Those fit a strategy that picks among configurations daily,
not a general harness, so they are left out. Its heavyweight pre-registration process (a frozen parameter stamp plus
a new registration for every change) suits one long experiment. §4's lighter registered/exploratory flag gets most of
that value for a multi-strategy engine.

## 11. What this engine already does better — keep it

PSR, DSR (`deflated_sharpe_from_trade_sets`), PBO (`pbo_cscv`), the survival gate with MC P(ruin), per-symbol
breadth, and fail-loud fold accounting (`n_failed_folds`, `oos_error`) have no equivalent in the origin harness. None of
the above replaces them. §2 and §3 add evidence beside them, and §4 feeds DSR a more honest trial count.
