"""Run manifest + registration — design docs/design/2026-09-27-harness-integrity-controls.md §4.

A manifest has two parts. The STAMP is everything fixed before the run (engine version,
adapter identity, data fingerprint, search space, every run argument). The RUN part is
what the run produced. Registration compares only the stamp against one committed
BEFORE the run: an empty diff is REGISTERED (appended to the ledger), anything else is
EXPLORATORY. The ledger's trial totals are the honest `trials` for DSR.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

import wfa.manifest as mf  # noqa: E402


def _dt(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


class StampAdapter:
    bot_name = "stamptest"
    timeframe = "1d"

    def __init__(self, data_path: Path, choices=(1.0, 2.0)) -> None:
        self._data = data_path
        self._choices = list(choices)
        self.run_calls = 0

    def param_schema(self) -> dict:
        return {"k": {"type": "float", "choices": self._choices, "default": 1.0,
                      "help": "wording can change without changing the test"}}

    def recommended_windows(self) -> tuple[int, int]:
        return (6, 3)

    def default_objective(self) -> str:
        return "sortino"

    def data_snapshot_path(self) -> Path:
        return self._data

    def data_range(self) -> tuple[datetime, datetime]:
        return _dt(2020), _dt(2022)

    def run(self, params, start, end):
        self.run_calls += 1
        n = max(1, (end - start).days // 7)
        return pd.DataFrame({"pnl": [10.0 if i % 3 else -5.0 for i in range(n)]})


class VersionedAdapter(StampAdapter):
    def code_version(self) -> str:
        return "botrepo@abc123"


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    p = tmp_path / "ohlc.csv"
    p.write_text("t,o,h,l,c\n1,1,1,1,1\n")
    return p


@pytest.fixture
def clean_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mf, "engine_version", lambda root: _engine())


def _engine(sha: str = "e" * 40, code: str | None = "tree1:blob1", dirty: bool | None = False) -> dict:
    return {"sha": sha, "code": code, "dirty": dirty}


def _stamp(adapter, **overrides) -> dict:
    args = dict(train_months=None, test_months=None, objective_name=None, search_method="random",
                search_budget=10, min_trades_per_fold=10, seed=42, initial_capital=10_000.0,
                purge_days=0, window_check="warn", baselines=("default", "random"),
                baseline_k=20, engine_root=REPO)
    args.update(overrides)
    return mf.build_stamp(adapter, **args)


# ── the stamp ─────────────────────────────────────────────────────────────────

def test_stamp_resolves_adapter_defaults_and_is_json_plain(clean_engine, data_file) -> None:
    s = _stamp(StampAdapter(data_file))
    assert s["params"]["train_months"] == 6 and s["params"]["test_months"] == 3
    assert s["params"]["objective"] == "sortino"
    assert s["params"]["baselines"] == ["default", "random"]      # tuples normalised
    assert "help" not in s["search_space"]["k"]                    # wording is not identity
    assert json.loads(json.dumps(s)) == s


def test_digest_is_stable_and_moves_with_any_param(clean_engine, data_file) -> None:
    a = StampAdapter(data_file)
    assert mf.stamp_digest(_stamp(a)) == mf.stamp_digest(_stamp(a))
    assert mf.stamp_digest(_stamp(a)) != mf.stamp_digest(_stamp(a, seed=43))


def test_data_fingerprint_tracks_file_content(tmp_path: Path, data_file) -> None:
    before = mf.data_fingerprint(StampAdapter(data_file))
    data_file.write_text("t,o,h,l,c\n1,1,1,1,2\n")
    after = mf.data_fingerprint(StampAdapter(data_file))
    assert before["kind"] == "file" and before["sha256"] != after["sha256"]
    assert before["data_range"] == ["2020-01-01T00:00:00+00:00", "2022-01-01T00:00:00+00:00"]


def test_data_fingerprint_for_a_directory_and_a_missing_path(tmp_path: Path) -> None:
    d = tmp_path / "snap"
    d.mkdir()
    (d / "a.csv").write_text("1")
    (d / "b.csv").write_text("22")
    fp = mf.data_fingerprint(StampAdapter(d))
    assert fp["kind"] == "dir" and fp["n_files"] == 2 and fp["sha256"]
    assert mf.data_fingerprint(StampAdapter(tmp_path / "nope"))["kind"] == "missing"


def test_adapter_code_version_is_an_opt_in_capability(clean_engine, data_file) -> None:
    assert _stamp(VersionedAdapter(data_file))["adapter"]["code_version"] == "botrepo@abc123"
    plain = _stamp(StampAdapter(data_file))["adapter"]
    assert plain["code_version"] is None
    assert plain["source_sha256"]                                 # the adapter file itself is hashed


# ── registration ──────────────────────────────────────────────────────────────

def test_matching_stamp_is_registered_and_ledgered_every_time(clean_engine, data_file,
                                                              tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    s = _stamp(StampAdapter(data_file))
    mf.write_stamp(s, reg, "q1")
    for trials in (100, 120):
        status, reasons = mf.registration_status(s, reg, "q1")
        assert (status, reasons) == ("REGISTERED", [])
        mf.append_ledger(reg, "q1", s, {"n_trials_total": trials, "status": "OK"})
    assert mf.ledger_summary(reg, "q1") == {"n_reads": 2, "n_trials_total": 220}


def test_any_param_change_is_exploratory_and_named(clean_engine, data_file, tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    a = StampAdapter(data_file)
    mf.write_stamp(_stamp(a), reg, "q1")
    status, reasons = mf.registration_status(_stamp(a, seed=43), reg, "q1")
    assert status == "EXPLORATORY"
    assert any("params.seed" in r for r in reasons)


def test_a_changed_search_space_is_exploratory(clean_engine, data_file, tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    mf.write_stamp(_stamp(StampAdapter(data_file)), reg, "q1")
    wider = _stamp(StampAdapter(data_file, choices=(1.0, 2.0, 3.0)))
    status, reasons = mf.registration_status(wider, reg, "q1")
    assert status == "EXPLORATORY" and any("search_space" in r for r in reasons)


def test_no_stamp_is_exploratory(clean_engine, data_file, tmp_path: Path) -> None:
    status, reasons = mf.registration_status(_stamp(StampAdapter(data_file)),
                                             tmp_path / "registrations", "never_written")
    assert status == "EXPLORATORY" and any("no stamp" in r for r in reasons)


def test_dirty_or_changed_engine_is_exploratory_unless_drift_allowed(
        monkeypatch: pytest.MonkeyPatch, data_file, tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    a = StampAdapter(data_file)
    monkeypatch.setattr(mf, "engine_version", lambda root: _engine())
    mf.write_stamp(_stamp(a), reg, "q1")

    monkeypatch.setattr(mf, "engine_version", lambda root: _engine(dirty=True))
    status, reasons = mf.registration_status(_stamp(a), reg, "q1")
    assert status == "EXPLORATORY" and any("uncommitted" in r for r in reasons)

    monkeypatch.setattr(mf, "engine_version", lambda root: _engine(code="tree2:blob1"))
    status, reasons = mf.registration_status(_stamp(a), reg, "q1")
    assert status == "EXPLORATORY" and any("engine code changed" in r for r in reasons)
    assert mf.registration_status(_stamp(a), reg, "q1", allow_engine_drift=True)[0] == "REGISTERED"


def test_head_moving_without_engine_change_stays_registered(monkeypatch: pytest.MonkeyPatch,
                                                           data_file, tmp_path: Path) -> None:
    # Committing the stamp (or a ledger row, a test, a doc) moves HEAD but not the engine code.
    reg = tmp_path / "registrations"
    a = StampAdapter(data_file)
    monkeypatch.setattr(mf, "engine_version", lambda root: _engine(sha="e" * 40))
    mf.write_stamp(_stamp(a), reg, "q1")
    monkeypatch.setattr(mf, "engine_version", lambda root: _engine(sha="f" * 40))
    assert mf.registration_status(_stamp(a), reg, "q1") == ("REGISTERED", [])


def test_unknown_engine_version_is_exploratory(monkeypatch: pytest.MonkeyPatch, data_file,
                                               tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    monkeypatch.setattr(mf, "engine_version", lambda root: _engine(sha=None, code=None, dirty=None))
    s = _stamp(StampAdapter(data_file))
    mf.write_stamp(s, reg, "q1")
    status, reasons = mf.registration_status(s, reg, "q1")
    assert status == "EXPLORATORY" and any("unknown" in r for r in reasons)


def test_write_stamp_never_overwrites(clean_engine, data_file, tmp_path: Path) -> None:
    reg = tmp_path / "registrations"
    s = _stamp(StampAdapter(data_file))
    mf.write_stamp(s, reg, "q1")
    with pytest.raises(FileExistsError):
        mf.write_stamp(s, reg, "q1")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _load_cli(monkeypatch: pytest.MonkeyPatch, adapter: object):
    spec = importlib.util.spec_from_file_location("run_wfa_manifest_under_test",
                                                  REPO / "scripts" / "run_wfa.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_wfa_manifest_under_test"] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_adapter", lambda bot: adapter)
    return mod


def _main(mod, monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["run_wfa.py", "--bot", "x", "--search", "grid",
                                      "--min-trades", "1", *argv])
    try:
        mod.main()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    return 0


def test_cli_write_stamp_then_registered_run(monkeypatch: pytest.MonkeyPatch, clean_engine,
                                             data_file, tmp_path: Path) -> None:
    reg, out = tmp_path / "registrations", tmp_path / "out"
    adapter = StampAdapter(data_file)
    mod = _load_cli(monkeypatch, adapter)

    assert _main(mod, monkeypatch, "--write-stamp", "q1", "--registry-dir", str(reg)) == 0
    assert (reg / "q1.json").exists()
    assert adapter.run_calls == 0                     # writing a stamp never runs the WFA

    assert _main(mod, monkeypatch, "--register", "q1", "--registry-dir", str(reg),
                 "--out", str(out)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["registration"]["status"] == "REGISTERED"
    assert manifest["stamp_sha256"] == mf.stamp_digest(manifest["stamp"])
    assert manifest["run"]["n_trials_total"] > 0
    assert json.loads((out / "wfa_result.json").read_text())["stamp_sha256"] == manifest["stamp_sha256"]
    assert mf.ledger_summary(reg, "q1")["n_reads"] == 1


def test_cli_changed_args_run_is_exploratory_and_not_ledgered(monkeypatch: pytest.MonkeyPatch,
                                                              clean_engine, data_file,
                                                              tmp_path: Path) -> None:
    reg, out = tmp_path / "registrations", tmp_path / "out"
    mod = _load_cli(monkeypatch, StampAdapter(data_file))
    _main(mod, monkeypatch, "--write-stamp", "q1", "--registry-dir", str(reg))
    code = _main(mod, monkeypatch, "--register", "q1", "--registry-dir", str(reg),
                 "--out", str(out), "--seed", "7")
    assert code == 0                                   # exploratory never changes exit status
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["registration"]["status"] == "EXPLORATORY"
    assert any("params.seed" in r for r in manifest["registration"]["reasons"])
    assert mf.ledger_summary(reg, "q1")["n_reads"] == 0
