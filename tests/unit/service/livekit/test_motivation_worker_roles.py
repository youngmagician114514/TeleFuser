"""Fast-response / batch worker roles for the Motivation scheduler."""

from __future__ import annotations

import pytest

from telefuser.service.livekit.motivation_controller import MotivationRuntimeController
from telefuser.service.livekit.motivation_execution import MotivationExecutionBridge
from telefuser.service.livekit.motivation_scheduler import (
    GpuSchedulingState,
    MotivationProfile,
    MotivationScheduler,
    MotivationSchedulerConfig,
    StaticMotivationProfileTable,
)
from telefuser.service.livekit.worker_pool import InProcessLiveKitWorkerPool

_PROFILES = (
    MotivationProfile(1, "high", 0.40, 0.68, 20.0),
    MotivationProfile(2, "high", 0.60, 0.68, 30.0),
    MotivationProfile(3, "high", 0.80, 0.67, 40.0),
)


def _scheduler(**overrides) -> MotivationScheduler:
    config = {
        "max_batch_size": 3,
        "include_idle_jobs": False,
        "worker_roles_enabled": True,
        "worker_role_cooldown_seconds": 0.0,
        "fast_worker_max_backlog": 4,
        "fast_workers_max": 2,
    }
    config.update(overrides)
    scheduler = MotivationScheduler(
        StaticMotivationProfileTable(_PROFILES),
        config=MotivationSchedulerConfig(**config),
        clock=lambda: 0.0,
    )
    scheduler.add_gpu(GpuSchedulingState("gpu-0", memory_free_gb=80.0))
    scheduler.add_gpu(GpuSchedulingState("gpu-1", memory_free_gb=80.0))
    return scheduler


def test_released_job_reports_whether_controls_changed() -> None:
    scheduler = _scheduler()
    scheduler.register_session("s", owner_gpu="gpu-0", now=0.0)
    first, _ = scheduler.submit_action("s", ["W"], now=0.0)
    assert first is not None and first.state_changed
    candidate = scheduler.find_best_local("gpu-0", now=0.0)
    scheduler.reserve(candidate, now=0.0)
    scheduler.complete(candidate, completed_at=0.4)
    # A raw state change without release does not consume the change flag.
    scheduler.submit_action("s", ["W"], now=0.5, release=False)
    repeated, _ = scheduler.submit_action("s", ["W"], now=1.0)
    assert repeated is not None and not repeated.state_changed
    scheduler.complete(scheduler.reserve(scheduler.find_best_local("gpu-0", now=1.0), now=1.0), completed_at=1.4)
    changed, _ = scheduler.submit_action("s", ["D"], now=2.0)
    assert changed is not None and changed.state_changed


def test_fast_worker_runs_b1_where_batch_worker_would_batch() -> None:
    def ready(scheduler: MotivationScheduler) -> None:
        for session_id in ("a", "b", "c"):
            scheduler.register_session(session_id, owner_gpu="gpu-0", now=0.0)
            scheduler.submit_action(session_id, ["W"], now=0.0)

    baseline = _scheduler(worker_roles_enabled=False)
    ready(baseline)
    assert baseline.find_best_local("gpu-0", now=0.0).batch_size > 1

    roles = _scheduler()
    ready(roles)
    roles.refresh_worker_roles(now=0.0)
    assert roles.worker_role("gpu-0") == "fast"
    candidate = roles.find_best_local("gpu-0", now=0.0)
    assert candidate.batch_size == 1
    assert candidate.policy_name == "motivation-fast"


def test_urgent_is_first_action_or_resume_after_pause_not_a_changed_intent() -> None:
    from telefuser.service.livekit.motivation_scheduler import SessionSchedulingState

    state = SessionSchedulingState("s", "gpu-0", 0.0, 1.0, pending_action_slots=8, resume_min_pause_seconds=1.0)

    def newest():
        return state.pending_action_queue[-1] if state.pending_action_queue else state.pending_action

    state.submit_action(job_id="a", controls=["W"], now=0.0, release=True)
    assert newest().urgent  # first action of the session
    state.submit_action(job_id="b", controls=["D"], now=0.5, release=True)
    assert newest().state_changed and not newest().urgent
    # A brief all-keys-up gap is not a pause.
    state.submit_action(job_id="-", controls=[], now=1.0, release=False)
    state.submit_action(job_id="c", controls=["D"], now=1.4, release=True)
    assert newest().job_id == "c" and not newest().urgent
    # A pause of at least resume_min_pause_seconds makes the next action urgent,
    # even with the same keys as before.
    state.submit_action(job_id="-", controls=[], now=2.0, release=False)
    state.submit_action(job_id="d", controls=["D"], now=3.5, release=False)
    state.submit_action(job_id="e", controls=["D"], now=4.0, release=True)
    assert newest().job_id == "e" and newest().urgent and not newest().state_changed


def test_resume_replaces_stale_queued_actions_so_it_is_the_queue_head() -> None:
    from telefuser.service.livekit.motivation_scheduler import SessionSchedulingState

    state = SessionSchedulingState("s", "gpu-0", 0.0, 1.0, pending_action_slots=4, resume_min_pause_seconds=1.0)
    for index, at in enumerate((0.0, 0.5, 1.0)):
        state.submit_action(job_id=f"old-{index}", controls=["W"], now=at, release=True)
    assert state.pending_action_count == 3
    state.submit_action(job_id="-", controls=[], now=1.2, release=False)
    state.submit_action(job_id="resume", controls=["A"], now=2.5, release=True)
    # No priority inversion: the urgent resume is the session's only pending job.
    assert state.pending_action.job_id == "resume" and state.pending_action.urgent
    assert state.pending_action_count == 1 and state.collapsed_jobs == 3


def test_fast_worker_serves_urgent_resume_before_continuation() -> None:
    scheduler = _scheduler()
    scheduler.register_session("steady", owner_gpu="gpu-0", now=0.0)
    scheduler.register_session("resuming", owner_gpu="gpu-0", now=0.0)
    scheduler.submit_action("steady", ["W"], now=0.0)
    first = scheduler.find_best_local("gpu-0", now=0.0)
    scheduler.complete(scheduler.reserve(first, now=0.0), completed_at=0.6)
    scheduler.submit_action("steady", ["W"], now=1.0)
    scheduler.submit_action("resuming", ["W"], now=1.0)
    scheduler.complete(scheduler.reserve(scheduler.find_best_local("gpu-0", now=1.0), now=1.0), completed_at=1.6)
    # Both sessions have run. "steady" continues; "resuming" pauses, then
    # resumes with the same keys, and only the resume is urgent.
    pending = {state.session_id for state in scheduler.sessions() if state.pending_action is not None}
    if "steady" not in pending:
        scheduler.submit_action("steady", ["W"], now=2.0)
    while scheduler.session("resuming").pending_action is not None:
        scheduler.complete(
            scheduler.reserve(scheduler.find_best_local("gpu-0", now=2.0), now=2.0), completed_at=2.0
        )
        if scheduler.session("steady").pending_action is None:
            scheduler.submit_action("steady", ["W"], now=2.0)
    scheduler.submit_action("resuming", [], now=2.0, release=False)
    scheduler.submit_action("resuming", ["W"], now=3.5)
    scheduler.refresh_worker_roles(now=3.5)
    assert scheduler.worker_role("gpu-0") == "fast"
    candidate = scheduler.find_best_local("gpu-0", now=3.5)
    assert candidate.session_ids == ("resuming",)


def test_fast_worker_returns_to_batch_under_demand_with_cooldown() -> None:
    scheduler = _scheduler(fast_workers_max=1, fast_worker_max_backlog=1, worker_role_cooldown_seconds=2.0)
    for session_id in ("a", "b", "c"):
        scheduler.register_session(session_id, owner_gpu="gpu-0", now=0.0)
    assert scheduler.refresh_worker_roles(now=0.0) == (("gpu-0", "fast"),)
    # 12 released jobs in the 5 s window = 2.4 jobs/s > 0.8 / 0.40 s = 2.0.
    for index in range(4):
        for session_id in ("a", "b", "c"):
            scheduler.submit_action(session_id, ["W", "D"][index % 2 : index % 2 + 1], now=0.25 * index)
    assert scheduler.refresh_worker_roles(now=1.0) == ()  # inside the cooldown
    changes = scheduler.refresh_worker_roles(now=2.5)
    assert ("gpu-0", "batch") in changes and ("gpu-1", "fast") in changes
    assert scheduler.worker_roles() == {"gpu-0": "batch", "gpu-1": "fast"}
    # The demoted worker batches again.
    assert scheduler.find_best_local("gpu-0", now=2.5).batch_size > 1
    snapshot = scheduler.diagnostics_snapshot()["worker_roles"]
    assert snapshot["transitions"] == {"to_fast": 2, "to_batch": 1}
    assert snapshot["loads"]["gpu-0"]["demand_jobs_per_second"] == pytest.approx(2.4)


def test_forced_fast_lane_moves_to_the_least_loaded_gpu() -> None:
    scheduler = _scheduler(fast_workers_min=1, fast_workers_max=1, fast_worker_max_backlog=0)
    scheduler.register_session("a", owner_gpu="gpu-0", now=0.0)
    scheduler.refresh_worker_roles(now=0.0)
    assert scheduler.worker_roles() == {"gpu-0": "fast", "gpu-1": "batch"}
    scheduler.submit_action("a", ["W"], now=0.1)
    scheduler.refresh_worker_roles(now=0.2)
    assert scheduler.worker_roles() == {"gpu-0": "batch", "gpu-1": "fast"}


def test_departed_session_releases_its_demand_history() -> None:
    scheduler = _scheduler()
    scheduler.register_session("a", owner_gpu="gpu-0", now=0.0)
    scheduler.submit_action("a", ["W"], now=0.0)
    scheduler.mark_departed("a", now=0.1)
    assert scheduler.worker_role_loads(now=0.2)["gpu-0"]["demand_jobs_per_second"] == 0.0
    assert "a" not in scheduler._release_history


def _queued_session(scheduler: MotivationScheduler) -> None:
    """One session with an in-flight W job and a full queue of four W heartbeats."""
    scheduler.register_session("s", owner_gpu="gpu-0", now=0.0)
    scheduler.submit_action("s", ["W"], now=0.0)
    scheduler.reserve(scheduler.find_best_local("gpu-0", now=0.0), now=0.0)
    for index in range(4):
        scheduler.submit_action("s", ["W"], now=0.1 * (index + 1))


def test_intent_change_replaces_stale_queued_actions() -> None:
    scheduler = _scheduler(worker_roles_enabled=False, pending_action_slots=4, collapse_stale_actions_on_change=True)
    _queued_session(scheduler)
    state = scheduler.session("s")
    assert state.pending_action_count == 4
    in_flight = state.in_flight
    job, _ = scheduler.submit_action("s", ["D"], now=0.5)
    assert job is not None and job.state_changed and job.controls == ("D",)
    assert state.pending_action == job and not state.pending_action_queue
    assert state.in_flight == in_flight  # running work is never cancelled
    lifecycle = scheduler.diagnostics_snapshot()["action_lifecycle"]
    assert lifecycle["collapsed_on_change"] == 4
    assert lifecycle["superseded_before_dispatch"] == 4
    assert lifecycle["dropped_pending_capacity"] == 0
    # A repeated heartbeat of the new intent queues normally behind it.
    scheduler.submit_action("s", ["D"], now=0.6)
    assert state.pending_action_count == 2


def test_without_collapse_new_intent_waits_behind_or_is_dropped() -> None:
    scheduler = _scheduler(worker_roles_enabled=False, pending_action_slots=4)
    _queued_session(scheduler)
    job, _ = scheduler.submit_action("s", ["D"], now=0.5)
    state = scheduler.session("s")
    # Four slots are full, so the new intent is a capacity drop.
    assert job is None
    assert [queued.controls for queued in (state.pending_action, *state.pending_action_queue)] == [("W",)] * 4


def test_stale_candidate_is_rejected_after_collapse() -> None:
    scheduler = _scheduler(worker_roles_enabled=False, pending_action_slots=4, collapse_stale_actions_on_change=True)
    scheduler.register_session("s", owner_gpu="gpu-0", now=0.0)
    scheduler.submit_action("s", ["W"], now=0.0)
    stale = scheduler.find_best_local("gpu-0", now=0.0)
    scheduler.submit_action("s", ["W"], now=0.1)
    scheduler.submit_action("s", ["D"], now=0.2)
    assert not scheduler.validate(stale, now=0.2)
    fresh = scheduler.find_best_local("gpu-0", now=0.2)
    assert fresh.job_ids == (scheduler.session("s").pending_action.job_id,)


def test_roles_disabled_keeps_every_worker_batch() -> None:
    scheduler = _scheduler(worker_roles_enabled=False)
    assert scheduler.refresh_worker_roles(now=0.0) == ()
    assert scheduler.worker_roles() == {"gpu-0": "batch", "gpu-1": "batch"}


class _FakeTimer:
    instances: list[_FakeTimer] = []

    def __init__(self, interval, function, args=None, kwargs=None) -> None:
        self.interval = interval
        self.cancelled = False
        self.daemon = False
        _FakeTimer.instances.append(self)

    def start(self) -> None:
        return None

    def cancel(self) -> None:
        self.cancelled = True


@pytest.mark.parametrize("roles_enabled", (False, True))
def test_fast_worker_skips_the_singleton_batch_gate(monkeypatch, roles_enabled: bool) -> None:
    _FakeTimer.instances.clear()
    monkeypatch.setattr("telefuser.service.livekit.motivation_execution.threading.Timer", _FakeTimer)
    now = [0.0]
    scheduler = MotivationScheduler(
        StaticMotivationProfileTable(
            (
                MotivationProfile(1, "b1_s4_w18_rho0_bf16", 0.4102, 0.68, 28.13),
                MotivationProfile(2, "b2_s4_w18_rho0_bf16", 0.7386, 0.68, 37.12),
            )
        ),
        config=MotivationSchedulerConfig(worker_roles_enabled=roles_enabled, worker_role_cooldown_seconds=0.0),
        clock=lambda: now[0],
    )
    scheduler.add_gpu(GpuSchedulingState("gpu-0", memory_free_gb=80.0))
    controller = MotivationRuntimeController(scheduler, dispatch=lambda lease: None, clock=lambda: now[0])
    controller.on_session_registered("s", owner_gpu="gpu-0", now=0.0, slack_seconds=0.05)
    dispatched = []
    bridge = MotivationExecutionBridge(
        controller,
        dispatch=lambda lease, payloads: dispatched.append((lease, payloads)),
        clock=lambda: now[0],
    )
    bridge.on_control_message("worker-0", "s", {"type": "control_state", "controls": ["W"]})
    if roles_enabled:
        assert len(dispatched) == 1 and _FakeTimer.instances == []
    else:
        assert dispatched == [] and len(_FakeTimer.instances) == 1
    bridge.close()


class _Runner:
    def __init__(self, pipeline_session_id: str) -> None:
        self.pipeline_session_id = pipeline_session_id


class _MultiSessionWorker:
    """Mimics MultiSessionLiveKitWorker: no worker-level pipeline_session_id."""

    def __init__(self) -> None:
        self._sessions = {"s1": _Runner("p1"), "s2": _Runner("p2")}
        self.batches: list[list[tuple[str, dict]]] = []

    def pipeline_session_id_for(self, session_id: str) -> str | None:
        runner = self._sessions.get(session_id)
        return None if runner is None else runner.pipeline_session_id

    def dispatch_batch(self, items: list[tuple[str, dict]]) -> None:
        self.batches.append(items)


def test_in_process_pool_resolves_multi_session_pipeline_routes() -> None:
    worker = _MultiSessionWorker()
    pool = InProcessLiveKitWorkerPool({"worker-0": worker})
    pool._task_workers.update({"s1": "worker-0", "s2": "worker-0"})
    assert pool.dispatch_owner("s1") == "worker-0"
    lease = type("Lease", (), {"candidate": type("Candidate", (), {"gpu_id": "worker-0"})()})()
    pool.dispatch_batch(lease, [("s1", {"controls": ["W"]}), ("s2", {"controls": ["D"]})])
    assert worker.batches == [[("s1", {"controls": ["W"]}), ("s2", {"controls": ["D"]})]]
