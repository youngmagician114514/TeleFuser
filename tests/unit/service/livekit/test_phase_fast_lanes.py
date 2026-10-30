"""Fast/batch denoise lanes in the shared phase queue, worker step selection and response metrics."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from telefuser.service.livekit.abot_phase_policy import select_phase_batch
from telefuser.service.livekit.phase_pool import (
    PhasePoolTask,
    PhaseStateCost,
    SharedPhaseQueue,
    is_urgent_job,
    plan_inflight_preemption,
    select_fast_ranks,
)
from tools.validation.abot_response_metrics import SessionResponseLog, compute_response_metrics


@dataclass
class _Load:
    slots: int = 12
    reserved_bytes: int = 0
    kv_budget_bytes: int = 10**12
    outstanding_seconds: float = 0.0
    queued_jobs: int = 0

    def seconds(self, phase: str, window: int, rows: int) -> float:
        return 0.02 * rows


def _task(sid: str, *, urgent: bool, ready_at: float, deadline: float = 10.0) -> PhasePoolTask:
    return PhasePoolTask(sid, f"job-{sid}", 18, 4, deadline, urgent=urgent, ready_at=ready_at)


def _dispatch(queue: SharedPhaseQueue, loads: dict, now: float = 0.0) -> dict[str, int]:
    placed: dict[str, int] = {}
    for item in queue.dispatch(
        loads, now=now, state_cost=lambda task, rank: PhaseStateCost(), reserve=lambda task, rank: None
    ):
        for task in item.tasks:
            placed[task.session_id] = item.rank
    return placed


def test_urgent_tasks_are_fifo_on_fast_rank_and_never_batched():
    queue = SharedPhaseQueue("denoise", (1, 2, 3), fast_ranks=frozenset({3}), fast_rows=3)
    loads = {rank: _Load() for rank in (1, 2, 3)}
    queue.submit(_task("late", urgent=True, ready_at=2.0))
    queue.submit(_task("early", urgent=True, ready_at=1.0))
    placed = _dispatch(queue, loads)
    # Only the FIFO head runs on the fast lane; the next urgent task waits.
    assert placed == {"early": 3}
    assert "late" in queue.pending
    queue.complete("early", 3)
    assert _dispatch(queue, loads) == {"late": 3}


def test_fast_rank_takes_ordinary_work_only_without_urgent_work():
    queue = SharedPhaseQueue("denoise", (1, 3), fast_ranks=frozenset({3}), fast_rows=3)
    loads = {1: _Load(slots=3), 3: _Load()}
    queue.submit(_task("steady-a", urgent=False, ready_at=0.0))
    queue.submit(_task("steady-b", urgent=False, ready_at=0.0))
    placed = _dispatch(queue, loads)
    # Batch rank 1 is full after one chunk; the idle fast rank flows to batch.
    assert sorted(placed.values()) == [1, 3]
    assert queue.lane_counts["ordinary_on_fast"] == 1

    queue2 = SharedPhaseQueue("denoise", (1, 3), fast_ranks=frozenset({3}), fast_rows=3)
    queue2.submit(_task("urgent", urgent=True, ready_at=0.0))
    queue2.submit(_task("steady", urgent=False, ready_at=0.0))
    placed = _dispatch(queue2, {1: _Load(), 3: _Load()})
    assert placed == {"urgent": 3, "steady": 1}


def test_waiting_urgent_head_blocks_ordinary_work_on_fast_and_spills_when_aged():
    queue = SharedPhaseQueue(
        "denoise", (1, 3), fast_ranks=frozenset({3}), fast_rows=3, urgent_spill_seconds=0.5
    )
    loads = {1: _Load(), 3: _Load()}
    queue.submit(_task("first", urgent=True, ready_at=0.0))
    queue.submit(_task("second", urgent=True, ready_at=0.1))
    queue.submit(_task("steady", urgent=False, ready_at=0.0))
    placed = _dispatch(queue, loads, now=0.2)
    assert placed == {"first": 3, "steady": 1}
    assert "second" in queue.pending
    placed = _dispatch(queue, loads, now=0.7)  # waited 0.6 s > spill threshold
    assert placed == {"second": 1}
    assert queue.lane_counts["urgent_spilled_to_batch"] == 1


def test_without_fast_ranks_urgent_flag_is_ignored():
    queue = SharedPhaseQueue("denoise", (1, 2))
    queue.submit(_task("a", urgent=True, ready_at=0.0, deadline=1.0))
    queue.submit(_task("b", urgent=False, ready_at=0.0, deadline=2.0))
    placed = _dispatch(queue, {1: _Load(), 2: _Load()})
    assert set(placed) == {"a", "b"} and not queue.lane_counts


def test_inflight_preemption_moves_ordinary_work_off_a_busy_fast_lane():
    queue = SharedPhaseQueue("denoise", (1, 2, 3), fast_ranks=frozenset({3}), fast_rows=3)
    loads = {1: _Load(slots=6), 2: _Load(slots=6), 3: _Load()}
    loads[1].outstanding_seconds = 1.0
    # Idle fast lane flowed to batch work: two ordinary chunks run on rank 3.
    queue.active.update({"steady-a": (3, 3), "steady-b": (3, 3)})
    assert plan_inflight_preemption(queue, loads, moving={}) == []  # no urgent work: keep them
    queue.submit(_task("turn", urgent=True, ready_at=0.0))
    moves = plan_inflight_preemption(queue, loads, moving={})
    # Both move to batch ranks; the less loaded rank 2 is filled first.
    assert moves == [("steady-a", 3, 2), ("steady-b", 3, 2)]
    assert plan_inflight_preemption(queue, loads, moving={"steady-a": object(), "steady-b": object()}) == []


def test_inflight_preemption_respects_batch_rows_and_memory():
    queue = SharedPhaseQueue("denoise", (1, 3), fast_ranks=frozenset({3}), fast_rows=3)
    loads = {1: _Load(slots=6), 3: _Load()}
    queue.active.update({"busy": (1, 3), "steady-a": (3, 3), "steady-b": (3, 3), "urgent": (3, 3)})
    queue.urgent_active["urgent"] = 3
    # Rank 1 has one free chunk of rows: only one ordinary chunk can move.
    assert plan_inflight_preemption(queue, loads, moving={}) == [("steady-a", 3, 1)]
    assert plan_inflight_preemption(queue, loads, moving={}, fits=lambda sid, rank: False) == []


def test_emergent_priority_dispatches_urgent_fifo_to_least_urgent_rank_without_dedicated_lanes():
    queue = SharedPhaseQueue("denoise", (1, 2), urgent_priority=True)
    loads = {1: _Load(slots=6), 2: _Load(slots=6)}
    queue.active["busy-urgent"] = (1, 3)
    queue.urgent_active["busy-urgent"] = 1
    queue.submit(_task("u1", urgent=True, ready_at=1.0))
    queue.submit(_task("u2", urgent=True, ready_at=2.0))
    queue.submit(_task("steady", urgent=False, ready_at=0.0))
    placed = _dispatch(queue, loads)
    # u1 goes to rank 2 (no urgent work yet); u2 then balances back to rank 1.
    assert placed["u1"] == 2 and placed["u2"] == 1
    # Ordinary work still uses any rank's remaining rows: no rank is reserved.
    assert placed["steady"] == 2
    assert queue.lane_counts["urgent_prioritized"] == 2


def test_urgent_first_leads_with_urgent_rows_and_fills_with_ordinary():
    runtime = SimpleNamespace(
        _requests={name: _Task() for name in ("late", "early", "steady-a", "steady-b", "other-key")},
        max_batch_size=9,
    )
    runtime._requests["other-key"] = _Task(key="refresh")
    load = _Load()
    metadata = {
        "steady-a": {"deadline": 2.0},
        "steady-b": {"deadline": 1.0},
        "other-key": {"deadline": 0.0, "urgent": True, "ready_at": 9.0},
        "late": {"deadline": 5.0, "urgent": True, "ready_at": 2.0},
        "early": {"deadline": 5.0, "urgent": True, "ready_at": 1.0},
    }
    selected = select_phase_batch(runtime, metadata, load, urgent_first=True)
    # Both compatible urgent Jobs FIFO, then the earliest-deadline ordinary fill.
    assert selected == ("early", "late", "steady-b")
    metadata.pop("late")
    metadata.pop("early")
    runtime._requests.pop("late")
    runtime._requests.pop("early")
    # The only urgent Job is incompatible with the others, so it leads alone.
    assert select_phase_batch(runtime, metadata, load, urgent_first=True) == ("other-key",)


def test_subset_trace_keeps_first_arrivals_and_all_their_events():
    from tools.validation.subset_abot_trace import subset_trace

    def life(sid, at, event):
        return {"offset_seconds": at, "sequence": int(at * 10), "trace_session_id": sid, "event": event}

    trace = {
        "name": "toy",
        "phases": [{"name": "p", "target_users": 3}],
        "lifecycle_trace": {
            "events": [life("c", 2.0, "session_arrival"), life("a", 0.0, "session_arrival")]
            + [life("b", 1.0, "session_arrival"), life("a", 5.0, "session_departure")]
        },
        "control_trace": {
            "events": [{"offset_seconds": t, "sequence": i, "trace_session_id": s, "controls": ["KeyW"]}
                       for i, (s, t) in enumerate((("a", 0.5), ("c", 2.5), ("b", 1.5)))]
        },
    }
    result = subset_trace(trace, 2)
    assert result["subset"]["kept_sessions"] == ["a", "b"]
    assert {event["trace_session_id"] for event in result["control_trace"]["events"]} == {"a", "b"}
    assert len(result["lifecycle_trace"]["events"]) == 3 and result["phases"][0]["target_users"] == 2
    with pytest.raises(ValueError):
        subset_trace(trace, 4)


def test_lane_helpers():
    assert select_fast_ranks((1, 2, 3), 1) == frozenset({3})
    assert select_fast_ranks((1, 2, 3), 0) == frozenset()
    with pytest.raises(ValueError):
        select_fast_ranks((1,), 1)
    action = SimpleNamespace(kind="action", state_changed=False, resumed=False)
    assert is_urgent_job(action, 0) and not is_urgent_job(action, 3)
    # A changed intent alone is ordinary; a resume after a pause is urgent.
    assert not is_urgent_job(SimpleNamespace(kind="action", state_changed=True, resumed=False), 3)
    assert is_urgent_job(SimpleNamespace(kind="action", state_changed=False, resumed=True), 3)
    assert not is_urgent_job(SimpleNamespace(kind="idle", state_changed=True, resumed=True), 0)


class _Task:
    def __init__(self, key: str = "denoise") -> None:
        self.full_shape = (1, 48, 3, 30, 52)
        self.refreshing = False
        self.timesteps = (0, 1, 2, 3)
        self.step_index = 1
        self.window = (18, 6)
        self._key = key

    def latent_batch_key(self) -> str:
        return self._key


def test_fast_worker_steps_only_urgent_rows_fifo():
    runtime = SimpleNamespace(_requests={"steady": _Task(), "u-late": _Task(), "u-early": _Task()}, max_batch_size=12)
    load = _Load()
    load.timings = {}
    load.seconds = lambda phase, window, rows: 0.02 * rows
    metadata = {
        "steady": {"deadline": 0.0},
        "u-late": {"deadline": 5.0, "urgent": True, "ready_at": 2.0},
        "u-early": {"deadline": 5.0, "urgent": True, "ready_at": 1.0},
    }
    selected = select_phase_batch(runtime, metadata, load, urgent_only=True)
    assert "steady" not in selected and "u-early" in selected
    # A batch worker keeps planning over every row.
    assert "steady" in select_phase_batch(runtime, metadata, load)


def test_response_metrics_definitions():
    log = SessionResponseLog(arrival=0.0, departure=20.0)
    # chunks: (released_at, completed_at, frames)
    log.generated = [(0.5, 1.0, 12), (1.5, 2.2, 12), (3.0, 3.4, 12), (5.0, 5.3, 12)]
    # change at 1.2 -> answered by release 1.5 done 2.2; change at 2.0 and 2.5:
    # 2.0 is superseded (2.5 arrives before the next release at 3.0); 2.5 -> 3.4.
    # change at 6.0 has no later release -> unanswered.
    log.changes = [1.2, 2.0, 2.5, 6.0]
    result = compute_response_metrics({"s": log})
    assert result["ttfc_seconds"]["p50"] == pytest.approx(1.0)
    assert result["changes"] == 4 and result["changes_superseded"] == 1 and result["changes_unanswered"] == 1
    assert result["a2f_gen_seconds"]["count"] == 2
    assert result["a2f_gen_seconds"]["max"] == pytest.approx(1.0)  # 2.2 - 1.2
    # Playout: chunk1 plays 1.0-2.0, chunk2 2.2-3.2, chunk3 starts at 3.4.
    assert result["a2f_vis_seconds"]["max"] == pytest.approx(1.0)
    assert result["a2f_gen_slo_1s_with_misses"] == pytest.approx(2 / 3)
    starved = compute_response_metrics({"s": log, "t": SessionResponseLog(arrival=0.0)})
    assert starved["ttfc_missing_sessions"] == 1


def test_engagement_metrics_cover_first_input_and_resumes():
    log = SessionResponseLog(arrival=0.0, departure=20.0)
    log.generated = [(0.5, 1.0, 12), (1.5, 2.2, 12), (6.0, 6.5, 12)]
    log.engagements = [(0.2, "first"), (5.8, "resume"), (9.0, "resume")]
    result = compute_response_metrics({"s": log})
    assert result["engage_first_gen_seconds"]["max"] == pytest.approx(0.8)  # 1.0 - 0.2
    assert result["engage_resume_gen_seconds"]["max"] == pytest.approx(0.7)  # 6.5 - 5.8
    assert result["engagements_unanswered"] == 1  # the 9.0 resume has no later chunk
    assert result["engage_gen_slo_1s_with_misses"] == pytest.approx(2 / 3)
