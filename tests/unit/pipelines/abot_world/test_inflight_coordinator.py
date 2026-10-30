"""Coordinator bookkeeping for step-granularity fast-lane preemption, without GPUs."""

from __future__ import annotations

from types import SimpleNamespace

from telefuser.service.livekit.abot_phase_policy import (
    ABotPhasePlanner,
    PhaseAdmission,
    PhasePartition,
    PhaseWorkerLoad,
)
from telefuser.service.livekit.motivation_scheduler import MotivationProfile
from telefuser.service.livekit.phase_pool import PhasePoolTask
from tools.validation.replay_abot_async_phase_trace import PhaseReplayCoordinator

FIDELITY = "b1_s2_w6_rho0_bf16"


class _Recorder:
    def __init__(self) -> None:
        self.sent: list[tuple[int, dict]] = []
        self.events = None

    def send(self, rank, command):
        self.sent.append((rank, command))

    def commands(self, kind):
        return [(rank, command) for rank, command in self.sent if command["command"] == kind]


def _coordinator(tmp_path):
    timings = {f"{phase}_w6": {3: 0.01} for phase in ("denoise", "refresh")}
    loads = {rank: PhaseWorkerLoad(rank, 6, 10_000, 10, 0, timings) for rank in range(3)}
    planner = ABotPhasePlanner([MotivationProfile(1, FIDELITY, 1.0, 0.9, 1.0)])
    partition = PhasePartition((0, 1), (2,), FIDELITY, 100, 0.9, 2)
    args = SimpleNamespace(
        output=tmp_path,
        duration=None,
        pending_slots=4,
        collection_window=0.5,
        attention="sdpa",
        backend="eager",
        latent_slots=6,
        fast_ranks=1,
        fast_rows=3,
        urgent_spill_seconds=None,
        metric_warmup=0.0,
        inflight_preemption=True,
    )
    scenario = SimpleNamespace(seed=17, session=SimpleNamespace(image_path="unused.png", prompt="world"))
    server = _Recorder()
    coordinator = PhaseReplayCoordinator(args, scenario, [], {"duration_seconds": 1.0}, server, loads, planner, partition)
    assert coordinator.fast_ranks == frozenset({1})
    return coordinator, server, loads


def _running_on_fast(coordinator, loads, sid="steady", job_id="job-steady"):
    """An ordinary chunk the idle fast lane admitted, now mid-denoise on rank 1."""
    choice = PhaseAdmission(1, 2, FIDELITY, 0.9, 0.5, 0.4, 0.1, 50, 0.0, 1.0)
    coordinator.owners[sid] = (1, 2)
    coordinator.reserved[sid] = 50
    coordinator._reserve_rank(sid, 1, 50)
    coordinator._reserve_rank(sid, 2, 50)
    coordinator.active[sid] = {"job_id": job_id, "denoise_seconds": 0.4, "choice": choice, "deadline": 9.0}
    coordinator.denoise_queue.active[sid] = (1, 3)
    loads[1].outstanding_seconds, loads[1].queued_jobs = 0.4, 1


def _urgent_waiting(coordinator):
    coordinator.denoise_queue.submit(PhasePoolTask("turn", "job-turn", 6, 2, 1.0, urgent=True, ready_at=0.0))


def test_preemption_moves_chunk_and_hands_ownership_to_batch_rank(tmp_path):
    coordinator, server, loads = _coordinator(tmp_path)
    _running_on_fast(coordinator, loads)
    coordinator._preempt_fast_lanes()
    assert server.commands("export_inflight") == []  # nothing urgent: keep batching on the idle lane
    _urgent_waiting(coordinator)
    coordinator._preempt_fast_lanes()
    [(rank, command)] = server.commands("export_inflight")
    assert rank == 1 and command["metadata"] == {
        "session_id": "steady",
        "job_id": "job-steady",
        "target_rank": 0,
        "min_remaining_steps": 2,
    }
    # Rows and predicted load move at once so the fast lane is free for the urgent head.
    assert coordinator.denoise_queue.active["steady"] == (0, 3)
    assert loads[1].queued_jobs == 0 and loads[0].queued_jobs == 1 and loads[0].outstanding_seconds == 0.4
    assert coordinator.state_reservations["steady", 0] == 50
    coordinator._preempt_fast_lanes()
    assert len(server.commands("export_inflight")) == 1  # an in-flight move is never requested twice

    coordinator._event(
        {"event": "inflight_ready", "rank": 0, "session_id": "steady", "job_id": "job-steady", "step_index": 1}
    )
    assert coordinator.owners["steady"] == (0, 2)
    assert coordinator.active["steady"]["choice"].denoise_rank == 0
    assert server.commands("evict") == [(1, {"command": "evict", "session_id": "steady"})]
    coordinator._event({"event": "state_evicted", "rank": 1, "session_id": "steady"})
    assert ("steady", 1) not in coordinator.state_reservations and coordinator.state_reservations["steady", 0] == 50
    assert coordinator.counts["inflight_migrations_at_step1"] == 1 and not coordinator.inflight_moves
    # Completion on the new owner closes the queue entry normally.
    metadata = {"session_id": "steady", "job_id": "job-steady", "fidelity": FIDELITY}
    coordinator._event({"event": "handoff_ready", "rank": 0, "phase": "latent", "metadata": metadata})
    assert "steady" not in coordinator.denoise_queue.active and loads[0].queued_jobs == 0


def test_rank_with_pending_eviction_is_never_a_target(tmp_path):
    # GPU regression: a stale copy still leaving the target dropped the move's
    # reservation when its state_evicted arrived, crashing kv_committed.
    coordinator, server, loads = _coordinator(tmp_path)
    _running_on_fast(coordinator, loads)
    coordinator.evicting.add(("steady", 0))
    _urgent_waiting(coordinator)
    coordinator._preempt_fast_lanes()
    assert server.commands("export_inflight") == [] and coordinator.denoise_queue.active["steady"] == (1, 3)


def test_unavailable_export_reverts_once_and_blocks_retries(tmp_path):
    coordinator, server, loads = _coordinator(tmp_path)
    _running_on_fast(coordinator, loads)
    _urgent_waiting(coordinator)
    coordinator._preempt_fast_lanes()
    coordinator._event(
        {"event": "inflight_unavailable", "rank": 1, "session_id": "steady", "job_id": "job-steady", "reason": "waiting"}
    )
    assert coordinator.denoise_queue.active["steady"] == (1, 3)
    assert loads[1].queued_jobs == 1 and loads[0].queued_jobs == 0
    assert server.commands("evict") == [(0, {"command": "evict", "session_id": "steady"})]
    assert coordinator.counts["inflight_reverted_waiting"] == 1
    coordinator._event({"event": "state_evicted", "rank": 0, "session_id": "steady"})
    assert ("steady", 0) not in coordinator.state_reservations and coordinator.state_reservations["steady", 1] == 50
    coordinator._preempt_fast_lanes()
    assert len(server.commands("export_inflight")) == 1  # this job is not retried


def test_near_done_export_is_reverted_without_retry(tmp_path):
    coordinator, server, loads = _coordinator(tmp_path)
    _running_on_fast(coordinator, loads)
    _urgent_waiting(coordinator)
    coordinator._preempt_fast_lanes()
    coordinator._event(
        {"event": "inflight_unavailable", "rank": 1, "session_id": "steady", "job_id": "job-steady", "reason": "near_done"}
    )
    assert coordinator.counts["inflight_reverted_near_done"] == 1
    assert coordinator.denoise_queue.active["steady"] == (1, 3)
    coordinator._preempt_fast_lanes()
    assert len(server.commands("export_inflight")) == 1


def test_chunk_finishing_before_export_completes_on_its_fast_lane(tmp_path):
    coordinator, server, loads = _coordinator(tmp_path)
    _running_on_fast(coordinator, loads)
    _urgent_waiting(coordinator)
    coordinator._preempt_fast_lanes()
    metadata = {"session_id": "steady", "job_id": "job-steady", "fidelity": FIDELITY}
    coordinator._event({"event": "handoff_ready", "rank": 1, "phase": "latent", "metadata": metadata})
    assert not coordinator.inflight_moves and "steady" not in coordinator.denoise_queue.active
    assert loads[0].queued_jobs == 0 and loads[1].queued_jobs == 0
    assert coordinator.counts["inflight_reverted_left_denoise"] == 1
    assert "steady" in coordinator.refresh_queue.pending
    # The worker's late answer to the export is ignored.
    coordinator._event(
        {"event": "inflight_unavailable", "rank": 1, "session_id": "steady", "job_id": "job-steady", "reason": "not_active"}
    )
    assert coordinator.counts["inflight_preemptions_reverted"] == 1
