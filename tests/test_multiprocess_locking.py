from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import Tuple

from taxonomy.efficacy import EfficacyTracker
from taxonomy.locking import cross_process_lock
from taxonomy.telemetry import TelemetryCollector
from taxonomy.tracker import UsageTracker


def _usage_worker(args: Tuple[str, int, int]) -> None:
    log_path_str, worker_id, iterations = args
    tracker = UsageTracker(log_path=Path(log_path_str))
    for i in range(iterations):
        tracker.record_hit("shared-skill")


def _telemetry_override_worker(args: Tuple[str, int, int]) -> None:
    log_path_str, worker_id, iterations = args
    collector = TelemetryCollector(log_path=Path(log_path_str), persist=True)
    for i in range(iterations):
        collector.record_override(
            prompt=f"worker {worker_id} iter {i}",
            routed_skills=["skill-a"],
            actual_skills=["skill-b"],
            notes="mp-test",
        )


def _efficacy_outcome_worker(args: Tuple[str, str, int, int]) -> None:
    storage_path_str, ws_dir_str, worker_id, iterations = args
    tracker = EfficacyTracker(
        storage_path=Path(storage_path_str),
        workspace_root=Path(ws_dir_str),
    )
    for i in range(iterations):
        tracker.record_direct_outcome(
            ["shared-skill"],
            outcome="committed",
            test_passed=True,
            notes=f"w{worker_id}-{i}",
        )


def _probe_lock_once(target_str: str, timeout_s: float, q: multiprocessing.Queue) -> None:
    try:
        with cross_process_lock(Path(target_str), timeout_s=timeout_s):
            q.put("acquired")
    except TimeoutError:
        q.put("timeout")
    except Exception as exc:
        q.put(f"error:{type(exc).__name__}:{exc}")


def test_usage_tracker_multiprocess_no_lost_updates(tmp_path: Path) -> None:
    log_path = tmp_path / "usage.json"
    workers = 6
    iterations = 12
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        pool.map(_usage_worker, [(str(log_path), wid, iterations) for wid in range(workers)])

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["total_queries"] == workers * iterations
    assert data["skills"]["shared-skill"]["hit_count"] == workers * iterations


def test_telemetry_collector_multiprocess_no_lost_updates(tmp_path: Path) -> None:
    log_path = tmp_path / "telemetry.json"
    workers = 6
    iterations = 10
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        pool.map(_telemetry_override_worker, [(str(log_path), wid, iterations) for wid in range(workers)])

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["user_overrides"] == workers * iterations
    assert len(data["overrides"]) == 50


def test_efficacy_tracker_multiprocess_no_lost_updates(tmp_path: Path) -> None:
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True)
    storage_path = tmp_path / "efficacy.json"
    workers = 6
    iterations = 8
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        pool.map(
            _efficacy_outcome_worker,
            [(str(storage_path), str(ws_dir), wid, iterations) for wid in range(workers)],
        )

    fresh = EfficacyTracker(storage_path=storage_path, workspace_root=ws_dir)
    rec = fresh.get_skill_stats("shared-skill")
    assert rec is not None
    expected = workers * iterations
    assert rec.total_dispatches == expected
    assert rec.evaluated_sessions == expected
    assert rec.commits_count == expected
    assert rec.tests_passed == expected
    assert len(fresh._sessions) == expected


def test_cross_process_lock_reentrant_same_thread(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    ctx = multiprocessing.get_context("spawn")

    with cross_process_lock(target, timeout_s=2.0):
        with cross_process_lock(target, timeout_s=0.2):
            pass

        # After inner exit, outer lock must still hold OS lock across processes
        q1 = ctx.Queue()
        p1 = ctx.Process(target=_probe_lock_once, args=(str(target), 0.15, q1))
        p1.start()
        p1.join(timeout=10)
        assert p1.exitcode == 0
        assert q1.get(timeout=2) == "timeout"

    # After outer exit, another process must acquire cleanly
    q2 = ctx.Queue()
    p2 = ctx.Process(target=_probe_lock_once, args=(str(target), 2.0, q2))
    p2.start()
    p2.join(timeout=10)
    assert p2.exitcode == 0
    assert q2.get(timeout=2) == "acquired"
