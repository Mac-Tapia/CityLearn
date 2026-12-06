"""Validate the two-phase dynamic-backfill scheduling rule.

Rule under test (`_run_backfill_schedule`), 3 MADRL (owner, 2026-12-03):
  * Phase 1 = HAPPO x3 starts first; phase 2 = MATD3 + MAAC.
  * Phase 2 NEVER starts before a phase-1 job completes.
  * HAPPO/S completion makes MAAC/S and MATD3/S eligible; eligible jobs are admitted
    lightest-first (MAAC before MATD3) while concurrency slots are free.
  * Works dynamically/flexibly regardless of completion order and on full resume
    (all phase-1 jobs skipped/instant).
"""
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_a100_official_launcher as launcher


def _jobs():
    phase1 = [
        {"name": "happo", "scenario": "E1"},
        {"name": "happo", "scenario": "E2"},
        {"name": "happo", "scenario": "E3"},
    ]
    phase2 = [
        {"name": "matd3", "scenario": "E1"},
        {"name": "matd3", "scenario": "E2"},
        {"name": "matd3", "scenario": "E3"},
        {"name": "maac", "scenario": "E1"},
        {"name": "maac", "scenario": "E2"},
        {"name": "maac", "scenario": "E3"},
    ]
    return phase1, phase2


class _Recorder:
    """submit_fn that records start order and lets the test release completions."""

    def __init__(self, *, instant=False, exit_codes=None):
        self.lock = threading.Lock()
        self.start_order = []
        self.max_concurrent = 0
        self._active = 0
        self._instant = instant
        self._exit_codes = exit_codes or {}
        # gate per job key so the test controls completion order
        self._gates = {}

    def _key(self, job):
        return f"{job['name']}/{job['scenario']}"

    def gate(self, key):
        ev = self._gates.setdefault(key, threading.Event())
        return ev

    def submit(self, pool, job):
        key = self._key(job)
        with self.lock:
            self.start_order.append(key)
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)

        def _work():
            if not self._instant:
                self.gate(key).wait(timeout=10)
            with self.lock:
                self._active -= 1
            return int(self._exit_codes.get(key, 0))

        return pool.submit(_work)


def _wait_started(rec, count, prefix=None, tries=300):
    for _ in range(tries):
        with rec.lock:
            started = [s for s in rec.start_order if prefix is None or s.startswith(prefix)]
        if len(started) >= count:
            return started
        time.sleep(0.01)
    with rec.lock:
        return [s for s in rec.start_order if prefix is None or s.startswith(prefix)]


def test_phase2_never_before_phase1_and_scenario_paired():
    phase1, phase2 = _jobs()
    rec = _Recorder(instant=False)
    failures = []

    def _driver():
        try:
            # Cap 4: the 3 HAPPO jobs start, NO phase-2 job before a HAPPO completes.
            started = _wait_started(rec, 3)
            time.sleep(0.05)
            with rec.lock:
                started = list(rec.start_order)
            assert sorted(started) == ["happo/E1", "happo/E2", "happo/E3"], started

            # HAPPO/E1 done -> its pair (MAAC/E1, MATD3/E1) is eligible; 2 free slots -> both start,
            # lightest first, and nothing from E2/E3 yet.
            rec.gate("happo/E1").set()
            p2 = _wait_started(rec, 2, ("maac", "matd3"))
            assert p2 == ["maac/E1", "matd3/E1"], p2

            # HAPPO/E2 done -> one slot frees -> MAAC/E2 (lightest) only.
            rec.gate("happo/E2").set()
            p2 = _wait_started(rec, 3, ("maac", "matd3"))
            time.sleep(0.05)
            with rec.lock:
                p2 = [s for s in rec.start_order if s.startswith(("maac", "matd3"))]
            assert p2 == ["maac/E1", "matd3/E1", "maac/E2"], p2

            for key in ("happo/E3", "maac/E1", "matd3/E1", "maac/E2", "matd3/E2", "maac/E3", "matd3/E3"):
                rec.gate(key).set()
        except AssertionError as error:  # surfaced in the main thread
            failures.append(error)
            for job in phase1 + phase2:
                rec.gate(f"{job['name']}/{job['scenario']}").set()

    t = threading.Thread(target=_driver, daemon=True)
    t.start()
    rc = launcher._run_backfill_schedule(
        phase1_jobs=phase1, phase2_jobs=phase2, max_workers=4, submit_fn=rec.submit
    )
    t.join(timeout=15)
    assert not failures, failures
    assert rc == 0
    assert rec.max_concurrent <= 4
    # All 9 jobs ran exactly once.
    assert sorted(rec.start_order) == sorted(
        f"{j['name']}/{j['scenario']}" for j in (phase1 + phase2)
    )


def test_full_resume_phase1_all_instant_admits_all_phase2():
    """On resume where every phase-1 job is already complete (skipped -> instant 0),
    all 6 phase-2 jobs must still be admitted (no deadlock)."""
    phase1, phase2 = _jobs()
    rec = _Recorder(instant=True)
    rc = launcher._run_backfill_schedule(
        phase1_jobs=phase1, phase2_jobs=phase2, max_workers=6, submit_fn=rec.submit
    )
    assert rc == 0
    assert len(rec.start_order) == 9
    assert sorted(rec.start_order) == sorted(
        f"{j['name']}/{j['scenario']}" for j in (phase1 + phase2)
    )


def test_failure_exit_code_surfaces():
    phase1, phase2 = _jobs()
    rec = _Recorder(instant=True, exit_codes={"matd3/E2": 7})
    rc = launcher._run_backfill_schedule(
        phase1_jobs=phase1, phase2_jobs=phase2, max_workers=6, submit_fn=rec.submit
    )
    assert rc == 7


def test_lightest_first_ordering():
    _, phase2 = _jobs()
    ordered = sorted(phase2, key=launcher._job_backfill_weight)
    names = [f"{j['name']}/{j['scenario']}" for j in ordered]
    assert names == [
        "maac/E1", "maac/E2", "maac/E3", "matd3/E1", "matd3/E2", "matd3/E3",
    ]


def test_launcher_declares_only_the_three_thesis_madrl():
    assert launcher.ALGORITHMS == ("happo", "matd3", "maac")
    assert launcher.TWO_PHASE_P1_HM == ("happo",)
    assert launcher.TWO_PHASE_P2_HM == ("matd3", "maac")
    assert set(launcher.EST_MIN_PER_EPISODE_BY_ALGO) == {"happo", "matd3", "maac"}
    args = launcher.parse_args(["--schema-path", "data/campaigns/site/schema.json"])
    assert args.execution_mode == launcher.EXECUTION_MODE
    assert not any("masac" in name for name in vars(args))


def test_launcher_has_no_default_schema():
    """SPEC-016 D-V6-117: the launcher refuses to run without the site schema."""
    with pytest.raises(SystemExit):
        launcher.parse_args([])
    assert not hasattr(launcher, "DEFAULT_SCHEMA")
