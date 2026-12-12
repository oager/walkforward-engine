"""Run manifest + registration — design docs/design/2026-09-27-harness-integrity-controls.md §4.

A manifest has two parts:
  - STAMP: everything fixed BEFORE a run — engine version, adapter identity, data
    fingerprint, search space, every run argument.
  - RUN: what the run produced — timestamps, fold counts, trial count, headline numbers.

Registration compares only the stamp against one committed BEFORE the run
(`registrations/<name>.json`, written with `--write-stamp <name>`):
  - no differences -> REGISTERED, and the read is appended to `registrations/ledger.jsonl`;
  - any difference -> EXPLORATORY, with every difference named.
Exploratory runs are labelled, not forbidden. The ledger's totals (reads x the search
inside each) are the honest `trials` for `deflated_sharpe_from_trade_sets`.

Contract-only, plus one opt-in capability: `adapter.code_version() -> str` (e.g. the bot
repo's git sha). The adapter file's own hash cannot see the backtest code it calls, so an
adapter without it records `code_version: None`.

Not to be confused with `wfa/registry.py`, which loads adapters.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import numbers
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1
LEDGER_NAME = "ledger.jsonl"
REGISTRY_DIRNAME = "registrations"
# What "the engine" is for registration: its package and its CLI. Adapters live in their
# bots' repos and declare their own version via the opt-in `code_version()`.
ENGINE_PATHS = ("wfa", "scripts/run_wfa.py")
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# ── helpers ───────────────────────────────────────────────────────────────────

def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _clean(obj):
    """JSON-plain copy: tuples -> lists, datetimes/paths -> str, non-finite floats -> None.
    A fresh stamp then compares equal to one read back from disk, and files stay strict JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, numbers.Integral):          # incl. numpy ints, which are not `int`
        return int(obj)
    if isinstance(obj, numbers.Real):              # incl. numpy floats
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _check_name(name: str) -> None:
    if not _NAME_RE.match(name or ""):
        raise ValueError(f"registration name must match {_NAME_RE.pattern!r}, got {name!r}")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── the stamp's parts ─────────────────────────────────────────────────────────

def engine_version(root: Path) -> dict:
    """HEAD sha (provenance only), the engine CODE identity, and a dirty flag.

    `code` = git's object ids for ENGINE_PATHS at HEAD. Registration compares `code`, not
    HEAD: committing the stamp itself — or a ledger row, a test, a doc — moves HEAD without
    changing the engine, and must not turn the pre-registered read exploratory.
    Dirty = any uncommitted change under ENGINE_PATHS, including untracked files there.
    All None when `root` is not a git checkout.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()

    try:
        sha = git("rev-parse", "HEAD")
        code = ":".join(git("rev-parse", f"HEAD:{p}") for p in ENGINE_PATHS)
        status = git("status", "--porcelain", "--", *ENGINE_PATHS)
        return {"sha": sha or None, "code": code or None, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "code": None, "dirty": None}


def adapter_identity(adapter) -> dict:
    """Who produced the trades: names, the adapter source file's hash, and — if the adapter
    offers it — `code_version()` for the backtest code the adapter calls."""
    cls = type(adapter)
    source_sha = None
    try:
        path = inspect.getsourcefile(cls)
        if path:
            source_sha = _file_sha256(Path(path))
    except (TypeError, OSError):
        pass
    code_version = None
    if hasattr(adapter, "code_version"):
        try:
            code_version = str(adapter.code_version())
        except Exception as exc:  # recorded, not fatal: the stamp still diffs on it
            code_version = f"ERROR: {type(exc).__name__}: {exc}"
    return {"bot_name": getattr(adapter, "bot_name", None),
            "timeframe": getattr(adapter, "timeframe", None),
            "module": cls.__module__, "class": cls.__qualname__,
            "source_sha256": source_sha, "code_version": code_version}


def data_fingerprint(adapter) -> dict:
    """What data the trades came from. A file is hashed by content; a directory by its
    sorted (relative path, size, mtime) list — cheap, and catches in-place edits."""
    out: dict = {}
    try:
        p = Path(adapter.data_snapshot_path())
    except Exception as exc:
        out.update(kind="error", error=f"{type(exc).__name__}: {exc}")
    else:
        out["path"] = str(p)
        if p.is_file():
            out.update(kind="file", size=p.stat().st_size, sha256=_file_sha256(p))
        elif p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file())
            h = hashlib.sha256()
            for f in files:
                st = f.stat()
                h.update(f"{f.relative_to(p).as_posix()}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
            out.update(kind="dir", n_files=len(files), sha256=h.hexdigest())
        else:
            out.update(kind="other" if p.exists() else "missing")
    try:
        start, end = adapter.data_range()
        out["data_range"] = [start.isoformat(), end.isoformat()]
    except Exception as exc:
        out["data_range_error"] = f"{type(exc).__name__}: {exc}"
    return out


def build_stamp(adapter, *, train_months, test_months, objective_name, search_method,
                search_budget, min_trades_per_fold, seed, initial_capital, purge_days,
                window_check, baselines, baseline_k, engine_root) -> dict:
    """Everything fixed before a run, with adapter defaults resolved (so "None = adapter
    default" can't hide a change in the adapter's recommendation)."""
    rec_train, rec_test = adapter.recommended_windows()
    schema = adapter.param_schema()
    return _clean({
        "schema": SCHEMA_VERSION,
        "engine": engine_version(Path(engine_root)),
        "adapter": adapter_identity(adapter),
        "data": data_fingerprint(adapter),
        # `help` is wording, not identity — editing it must not make a read exploratory.
        "search_space": {name: {k: v for k, v in spec.items() if k != "help"}
                         for name, spec in schema.items()},
        "params": {
            "train_months": rec_train if train_months is None else train_months,
            "test_months": rec_test if test_months is None else test_months,
            "objective": objective_name or adapter.default_objective(),
            "search_method": search_method,
            "search_budget": search_budget,
            "min_trades_per_fold": min_trades_per_fold,
            "seed": seed,
            "initial_capital": initial_capital,
            "purge_days": purge_days,
            "window_check": window_check,
            "baselines": list(baselines),
            "baseline_k": baseline_k,
        },
    })


def stamp_digest(stamp: dict) -> str:
    return hashlib.sha256(json.dumps(stamp, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


# ── registration ──────────────────────────────────────────────────────────────

def _diff(expected, actual, path: str = "", labels: tuple[str, str] = ("stamp", "run")) -> list[str]:
    a, b = labels
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for k in sorted(set(expected) | set(actual)):
            p = f"{path}.{k}" if path else k
            if k not in expected:
                out.append(f"{p}: not in the {a}, {b} has {actual[k]!r}")
            elif k not in actual:
                out.append(f"{p}: {a} has {expected[k]!r}, {b} has none")
            else:
                out += _diff(expected[k], actual[k], p, labels)
        return out
    return [] if expected == actual else [f"{path}: {a}={expected!r} {b}={actual!r}"]


def write_stamp(stamp: dict, reg_dir, name: str) -> Path:
    """Write `<reg_dir>/<name>.json`. Never overwrites — a stamp is a commitment."""
    _check_name(name)
    path = Path(reg_dir) / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists — a stamp is written once; use a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
    return path


def registration_status(stamp: dict, reg_dir, name: str, *,
                        allow_engine_drift: bool = False) -> tuple[str, list[str]]:
    """("REGISTERED", []) or ("EXPLORATORY", reasons)."""
    _check_name(name)
    path = Path(reg_dir) / f"{name}.json"
    if not path.exists():
        return "EXPLORATORY", [f"no stamp at {path} — write one with --write-stamp {name} "
                               "and commit it BEFORE the run"]
    expected = json.loads(path.read_text())
    reasons = _diff({k: v for k, v in expected.items() if k != "engine"},
                    {k: v for k, v in stamp.items() if k != "engine"})
    if not allow_engine_drift:
        eng, exp_eng = stamp.get("engine") or {}, expected.get("engine") or {}
        if eng.get("code") is None:
            reasons.append("engine version unknown (not a git checkout?) — cannot show the "
                           "code matches the stamp")
        else:
            if eng.get("dirty"):
                reasons.append("engine has uncommitted changes — the code that ran is not a "
                               "committed version")
            if exp_eng.get("code") != eng.get("code"):
                reasons.append(f"engine code changed: stamp={exp_eng.get('code')} "
                               f"run={eng.get('code')}")
    return ("REGISTERED" if not reasons else "EXPLORATORY"), reasons


def append_ledger(reg_dir, name: str, stamp: dict, run_info: dict) -> dict:
    """Append one registered read to `<reg_dir>/ledger.jsonl` and return the row."""
    _check_name(name)
    row = _clean({"name": name, "registered_utc": now_utc(), "stamp_sha256": stamp_digest(stamp),
                  "engine_sha": (stamp.get("engine") or {}).get("sha"), **run_info})
    path = Path(reg_dir) / LEDGER_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def ledger_summary(reg_dir, name: str) -> dict:
    """Registered reads of `name` so far, and the IS trials summed across them — the honest
    `trials` input for DSR on any one of them."""
    path = Path(reg_dir) / LEDGER_NAME
    n_reads = n_trials = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("name") == name:
                n_reads += 1
                n_trials += int(row.get("n_trials_total") or 0)
    return {"n_reads": n_reads, "n_trials_total": n_trials}


def build_manifest(stamp: dict, run_info: dict, registration: dict) -> dict:
    return _clean({"schema": SCHEMA_VERSION, "stamp": stamp, "stamp_sha256": stamp_digest(stamp),
                   "run": run_info, "registration": registration})
