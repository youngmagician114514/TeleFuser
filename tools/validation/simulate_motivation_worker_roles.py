"""Discrete-event replay of the Motivation scheduler with fast/batch worker roles.

The replay drives the production ``MotivationScheduler`` and
``MotivationRuntimeController`` with a virtual clock.  Model execution is
replaced by the measured offline profile latency of the selected batch and
fidelity (optionally with multiplicative jitter).  Input release follows the
LiveKit bridge contract used by the action-trace suite: raw control updates
change the latest controls immediately, heartbeat/first-input updates release
one job at the next shared ``phase_seconds`` boundary.

This is a scheduling-policy experiment.  It does not model the bridge's 20 ms
singleton batch gate, migration transfers, decode/publish, or GPU contention
between concurrent invocations on one device.  Use it to compare policies on
the same trace, not as an end-to-end latency measurement.

Example::

    python -m tools.validation.simulate_motivation_worker_roles \\
        --trace-root /path/to/action_world_v4_batch_friendly_1s \\
        --profile /path/to/profile_evaluated.csv --gpus 4 --output result.json
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from telefuser.service.livekit.motivation_controller import DispatchLease, MotivationRuntimeController
from telefuser.service.livekit.motivation_scheduler import (
    GpuSchedulingState,
    MotivationScheduler,
    MotivationSchedulerConfig,
    load_motivation_profiles_csv,
)

_FIRST_INPUT_REASONS = frozenset({"first_nonempty_input", "resume_first_nonempty_input"})
_WORKLOADS = ("steady_control", "burst_join", "rapid_action_change", "interaction_pause", "mixed_nonstationary")

VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {"worker_roles_enabled": False},
    "roles_dynamic": {"worker_roles_enabled": True},
    "roles_min1": {"worker_roles_enabled": True, "fast_workers_min": 1, "fast_workers_max": 1},
    "roles_min2": {"worker_roles_enabled": True, "fast_workers_min": 2, "fast_workers_max": 2},
    "collapse": {"collapse_stale_actions_on_change": True},
    "collapse_min1": {
        "collapse_stale_actions_on_change": True,
        "worker_roles_enabled": True,
        "fast_workers_min": 1,
        "fast_workers_max": 1,
    },
}


@dataclass
class _Session:
    session_id: str
    gpu: str
    arrival: float
    active_since: float | None = None
    departure: float | None = None
    latest_controls: tuple[str, ...] = ()
    first_input: float | None = None
    chunks: list[float] = field(default_factory=list)
    changes: list[float] = field(default_factory=list)
    job_created: list[tuple[float, float]] = field(default_factory=list)
    changed_job_latency: list[float] = field(default_factory=list)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _load_events(trace_dir: Path) -> list[dict[str, Any]]:
    with (trace_dir / "events.jsonl").open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Replay:
    def __init__(
        self,
        events: list[dict[str, Any]],
        *,
        profile_path: Path,
        gpus: int,
        variant: dict[str, Any],
        phase_seconds: float,
        jitter: float,
        seed: int,
        frames_per_chunk: int,
    ) -> None:
        self.now = 0.0
        self.events = events
        self.phase_seconds = phase_seconds
        self.frames_per_chunk = frames_per_chunk
        self._rng = random.Random(seed)
        self._jitter = jitter
        config = MotivationSchedulerConfig(
            max_batch_size=4,
            pending_action_slots=4,
            include_idle_jobs=False,
            migration_enabled=False,
            **variant,
        )
        table = load_motivation_profiles_csv(profile_path, max_batch_size=4)
        self.scheduler = MotivationScheduler(table, config=config, clock=lambda: self.now)
        self.gpu_ids = [f"gpu-{index}" for index in range(gpus)]
        for gpu_id in self.gpu_ids:
            self.scheduler.add_gpu(GpuSchedulingState(gpu_id, memory_free_gb=80.0))
        self.controller = MotivationRuntimeController(self.scheduler, dispatch=self._dispatch, clock=lambda: self.now)
        self._queue: list[tuple[float, int, str, Any]] = []
        self._counter = itertools.count()
        self.sessions: dict[str, _Session] = {}
        self._phase_pending: set[str] = set()
        self._phase_armed_at: float | None = None
        self._phase_origin: float | None = None
        self.invocations: list[dict[str, Any]] = []

    def _push(self, at: float, kind: str, payload: Any) -> None:
        heapq.heappush(self._queue, (at, next(self._counter), kind, payload))

    def _dispatch(self, lease: DispatchLease) -> None:
        profile = lease.candidate.profile
        duration = profile.latency_seconds
        if self._jitter:
            duration *= math.exp(self._rng.gauss(0.0, self._jitter))
        role = self.scheduler.worker_role(lease.candidate.gpu_id)
        self.invocations.append(
            {
                "start": self.now,
                "duration": duration,
                "batch_size": lease.candidate.batch_size,
                "gpu": lease.candidate.gpu_id,
                "role": role,
                "fidelity": lease.candidate.fidelity,
                "quality": profile.quality,
            }
        )
        for job in lease.jobs:
            session = self.sessions.get(job.session_id)
            if session is not None:
                session.job_created.append((job.created_at, self.now + duration))
                if job.state_changed:
                    session.changed_job_latency.append(self.now + duration - job.created_at)
        self._push(self.now + duration, "complete", lease)

    def _next_phase(self, at: float) -> float:
        if self._phase_origin is None:
            self._phase_origin = at
        periods = math.floor(max(0.0, at - self._phase_origin) / self.phase_seconds) + 1
        return self._phase_origin + periods * self.phase_seconds

    def _drain(self) -> None:
        for _ in range(len(self.gpu_ids) + 1):
            if self.controller.schedule_once(now=self.now, run_placement=False) is None:
                break

    def _least_loaded_gpu(self) -> str:
        resident = {gpu_id: 0 for gpu_id in self.gpu_ids}
        for session in self.sessions.values():
            if session.departure is None:
                resident[session.gpu] += 1
        return min(self.gpu_ids, key=lambda gpu_id: (resident[gpu_id], gpu_id))

    def run(self) -> dict[str, Any]:
        for event in self.events:
            self._push(float(event["time"]), "trace", event)
        while self._queue:
            at, _, kind, payload = heapq.heappop(self._queue)
            self.now = max(self.now, at)
            if kind == "trace":
                self._trace(payload)
            elif kind == "phase":
                self._flush_phase()
            elif kind == "complete":
                self.controller.on_completion(payload, completed_at=self.now)
                for session_id in payload.candidate.session_ids:
                    session = self.sessions.get(session_id)
                    if session is not None and (session.departure is None or self.now <= session.departure):
                        session.chunks.append(self.now)
            self._drain()
        return self._summary()

    def _trace(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        session_id = event["session_id"]
        data = event.get("data", {})
        if kind == "session_arrival":
            gpu = self._least_loaded_gpu()
            self.sessions[session_id] = _Session(session_id, gpu, self.now)
            self.controller.on_session_registered(session_id, owner_gpu=gpu, now=self.now)
            return
        session = self.sessions.get(session_id)
        if session is None:
            return
        if kind == "session_departure":
            session.departure = self.now
            self._phase_pending.discard(session_id)
            self.controller.on_session_departed(session_id, now=self.now)
            return
        if kind == "user_active" and session.active_since is None:
            session.active_since = self.now
            return
        if kind == "user_idle":
            session.latest_controls = ()
            self.controller.on_action(session_id, (), now=self.now, release=False)
            return
        if kind != "action_update":
            return
        controls = tuple(sorted(str(value) for value in data.get("controls", ())))
        if controls and session.first_input is None:
            session.first_input = self.now
        if data.get("state_changed") and controls and controls != session.latest_controls:
            session.changes.append(self.now)
        session.latest_controls = controls
        self.controller.on_action(session_id, controls, now=self.now, release=False)
        release = bool(data.get("heartbeat")) or data.get("reason") in _FIRST_INPUT_REASONS
        if release and controls:
            self._phase_pending.add(session_id)
            boundary = self._next_phase(self.now)
            if self._phase_armed_at is None or self._phase_armed_at > boundary:
                self._phase_armed_at = boundary
                self._push(boundary, "phase", None)

    def _flush_phase(self) -> None:
        if self._phase_armed_at is None or self.now + 1e-9 < self._phase_armed_at:
            return
        self._phase_armed_at = None
        for session_id in sorted(self._phase_pending):
            session = self.sessions[session_id]
            if session.departure is None and session.latest_controls:
                self.controller.on_action(session_id, session.latest_controls, now=self.now, release=True)
        self._phase_pending.clear()

    def _summary(self) -> dict[str, Any]:
        a2f: list[float] = []
        first_frame: list[float] = []
        changed_jobs: list[float] = []
        unanswered = 0
        played = stalled = 0.0
        frames = 0
        active_seconds = 0.0
        for session in self.sessions.values():
            end = session.departure if session.departure is not None else self.now
            start = session.active_since if session.active_since is not None else session.arrival
            active_seconds += max(0.0, end - start)
            frames += self.frames_per_chunk * len(session.chunks)
            changed_jobs.extend(session.changed_job_latency)
            if session.first_input is not None:
                first_chunk = next((done for done in sorted(session.chunks) if done >= session.first_input), None)
                if first_chunk is not None:
                    first_frame.append(first_chunk - session.first_input)
            jobs = sorted(session.job_created)
            for changed_at in session.changes:
                answer = next((done for created, done in jobs if created >= changed_at - 1e-9), None)
                if answer is None or answer > end:
                    unanswered += 1
                else:
                    a2f.append(answer - changed_at)
            # Playback: starts at the first chunk; each chunk adds one second.
            if session.chunks:
                clock = session.chunks[0]
                buffer = 0.0
                for chunk_at in session.chunks:
                    if chunk_at > clock:
                        elapsed = chunk_at - clock
                        play = min(buffer, elapsed)
                        played += play
                        stalled += elapsed - play
                        buffer -= play
                        clock = chunk_at
                    buffer += 1.0
                if end > clock:
                    play = min(buffer, end - clock)
                    played += play
                    stalled += (end - clock) - play
        lifecycle = self.scheduler.diagnostics_snapshot()["action_lifecycle"]
        batch_sizes = [item["batch_size"] for item in self.invocations]
        by_role: dict[str, dict[str, float]] = {}
        for role in ("fast", "batch"):
            rows = [item for item in self.invocations if item["role"] == role]
            if rows:
                by_role[role] = {
                    "invocations": len(rows),
                    "mean_batch_size": statistics.fmean(item["batch_size"] for item in rows),
                    "busy_seconds": sum(item["duration"] for item in rows),
                }
        roles = self.scheduler.diagnostics_snapshot().get("worker_roles", {})
        quality = (
            sum(item["quality"] * item["batch_size"] for item in self.invocations) / sum(batch_sizes)
            if batch_sizes
            else None
        )
        return {
            "producer_fps_per_session": frames / active_seconds if active_seconds else 0.0,
            "cpr": played / (played + stalled) if played + stalled else 0.0,
            "mean_quality": quality,
            "a2f_count": len(a2f),
            "a2f_unanswered": unanswered,
            "a2f_p50": _percentile(a2f, 0.50),
            "a2f_p95": _percentile(a2f, 0.95),
            "a2f_p99": _percentile(a2f, 0.99),
            "a2f_mean": statistics.fmean(a2f) if a2f else None,
            # Benchmark-compatible definition: first non-empty input of a
            # session to its first generated chunk (once per session).
            "first_input_to_frame_p50": _percentile(first_frame, 0.50),
            "first_input_to_frame_p95": _percentile(first_frame, 0.95),
            # Release-to-output latency of jobs that carry a new intent.
            "changed_job_latency_p50": _percentile(changed_jobs, 0.50),
            "changed_job_latency_p95": _percentile(changed_jobs, 0.95),
            "invocations": len(self.invocations),
            "mean_batch_size": statistics.fmean(batch_sizes) if batch_sizes else 0.0,
            "action_lifecycle": {key: value for key, value in lifecycle.items() if key != "definition"},
            "by_role": by_role,
            "role_transitions": roles.get("transitions"),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--workloads", nargs="*", default=list(_WORKLOADS))
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--phase-seconds", type=float, default=0.5)
    parser.add_argument("--jitter", type=float, default=0.03, help="log-normal sigma on profile latency")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--frames-per-chunk", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results: dict[str, dict[str, Any]] = {}
    for workload in args.workloads:
        events = _load_events(args.trace_root / workload)
        for name in args.variants:
            replay = Replay(
                events,
                profile_path=args.profile,
                gpus=args.gpus,
                variant=VARIANTS[name],
                phase_seconds=args.phase_seconds,
                jitter=args.jitter,
                seed=args.seed,
                frames_per_chunk=args.frames_per_chunk,
            )
            summary = replay.run()
            results.setdefault(workload, {})[name] = summary
            print(
                f"{workload:22s} {name:14s} fps={summary['producer_fps_per_session']:.3f} "
                f"cpr={summary['cpr']:.3f} a2f_p50={summary['a2f_p50']:.3f} a2f_p95={summary['a2f_p95']:.3f} "
                f"first_frame_p95={summary['first_input_to_frame_p95']:.3f} "
                f"changed_job_p95={summary['changed_job_latency_p95']:.3f} meanB={summary['mean_batch_size']:.2f} "
                f"drops={summary['action_lifecycle']['dropped_pending_capacity']} roles={summary['role_transitions']}",
                flush=True,
            )
    if args.output is not None:
        args.output.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "results": results}, indent=2))


if __name__ == "__main__":
    main()
