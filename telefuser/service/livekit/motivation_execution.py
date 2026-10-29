"""LiveKit execution adapter for the motivation scheduling control plane.

The policy scheduler is transport agnostic.  This module supplies the small
adapter that turns a reserved ``(B, c, g)`` candidate into a bounded batch of
pipeline control messages and commits the reservation when model output has
entered the worker output path.  It intentionally does not reach into model
objects; workers and pipeline adapters remain the ownership boundary.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .motivation_batch_gate import MotivationBatchGate
from .motivation_controller import DispatchLease, MotivationRuntimeController

ControlDispatch = Callable[[DispatchLease, Sequence[tuple[str, dict[str, Any]]]], None]
ReleasePolicy = Callable[[dict[str, Any]], bool]

logger = logging.getLogger(__name__)
_EPSILON = 1e-9
_SESSION_DEPARTED_ERROR = "session departed before physical completion"
# Keep the collection delay bounded by a small control-plane window.  Larger
# profile-derived waits improve geometric throughput on paper but make a
# singleton action visibly late when a compatible peer does not arrive.
_DEFAULT_BATCH_COALESCE_MAX_WAIT_SECONDS = 0.020


@dataclass
class _LeaseProgress:
    """Track output arrival for one reserved batch."""

    lease: DispatchLease
    pending_session_ids: set[str] = field(default_factory=set)
    # The child dispatch trace marks the point at which model generation has
    # completed and the child has cleared its own physical in-flight state.
    # Scheduler credit is committed there; publisher/output events may arrive
    # later and must not commit the same lease a second time.
    compute_committed: bool = False


def _is_expected_departure_error(error: str) -> bool:
    """Return whether a child reports the expected session-retirement race.

    Process workers serialize exceptions with ``repr`` before sending them to
    the parent, so the same expected error can arrive either as the plain
    message or as ``RuntimeError('...')``.  Keep the matching deliberately
    exact so model, cache, and transport failures are not hidden as teardown.
    """

    normalized = str(error).strip()
    if normalized == _SESSION_DEPARTED_ERROR:
        return True
    # Isolated child services can reject a queued lease after the LiveKit
    # session has already sent its final stop.  The serialized exception names
    # the policy session rather than using the bridge's canonical message.
    if "policy session" in normalized and " is inactive" in normalized:
        return True
    return normalized in {
        f"RuntimeError({_SESSION_DEPARTED_ERROR!r})",
        f'RuntimeError("{_SESSION_DEPARTED_ERROR}")',
        f"ValueError({_SESSION_DEPARTED_ERROR!r})",
        f'ValueError("{_SESSION_DEPARTED_ERROR}")',
    }


def release_on_control_state(chunk: dict[str, Any]) -> bool:
    """Release a job for one complete heartbeat/control-state message.

    A caller that aggregates sub-second input transitions can provide a
    different policy. The bridge applies the one-second gate around this
    predicate, so a browser's immediate key transition updates latest state
    without creating another job before the next heartbeat window.
    """

    if chunk.get("type") == "control_state":
        controls = bool(chunk.get("controls"))
        if not controls:
            return False
        # Action-only trace replay carries the producer's release decision so
        # immediate state changes can update the latest controls without
        # creating a job. Ordinary browser messages do not carry these
        # optional fields and retain the historical heartbeat-window behavior.
        if "heartbeat" in chunk or "reason" in chunk:
            reason = str(chunk.get("reason", ""))
            return bool(chunk.get("heartbeat")) or reason in {
                "first_nonempty_input",
                "resume_first_nonempty_input",
            }
        return controls
    return chunk.get("type") == "control"


class MotivationExecutionBridge:
    """Connect normalized worker events to a motivation runtime controller.

    ``on_control_message`` returns ``True`` when the bridge consumed the
    message.  A worker must then avoid forwarding it directly to the model;
    the bridge will release the latest action according to ``release_policy``
    and dispatch it as part of a globally selected batch.  ``stop`` messages
    are deliberately left to the normal worker path after the policy session
    is marked departed.

    The bridge is opt-in and expects the supplied controller to have one GPU
    state per worker identifier.  It can be used by both the in-process and
    parent-transport ``process-nccl`` worker pools.
    """

    def __init__(
        self,
        controller: MotivationRuntimeController,
        *,
        dispatch: ControlDispatch,
        release_policy: ReleasePolicy = release_on_control_state,
        heartbeat_interval_seconds: float = 0.5,
        phase_sync_action_release: bool = False,
        clock: Callable[[], float] = time.monotonic,
        batch_gate: MotivationBatchGate | None = None,
        enable_batch_gate: bool = True,
        defer_scheduling: bool = False,
        placement_interval_seconds: float | None = None,
    ) -> None:
        self.controller = controller
        self.dispatch = dispatch
        if heartbeat_interval_seconds <= 0 or not math.isfinite(heartbeat_interval_seconds):
            raise ValueError("heartbeat_interval_seconds must be positive and finite")
        self.release_policy = release_policy
        self._heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self._clock = clock
        if not isinstance(phase_sync_action_release, bool):
            raise TypeError("phase_sync_action_release must be a bool")
        self._phase_sync_action_release = phase_sync_action_release
        if not isinstance(enable_batch_gate, bool):
            raise TypeError("enable_batch_gate must be a bool")
        if not isinstance(defer_scheduling, bool):
            raise TypeError("defer_scheduling must be a bool")
        if placement_interval_seconds is not None and (
            placement_interval_seconds <= 0 or not math.isfinite(placement_interval_seconds)
        ):
            raise ValueError("placement_interval_seconds must be positive and finite")
        self._defer_scheduling = defer_scheduling
        # Only Motivation owns a two-stage placement policy. Baselines keep
        # their existing event-driven bridge behavior even if a caller passes
        # the shared runtime configuration value.
        self._placement_interval_seconds = (
            float(placement_interval_seconds)
            if placement_interval_seconds is not None
            and getattr(controller.scheduler, "policy_name", "motivation") == "motivation"
            else None
        )
        # The batch gate is only meaningful for Motivation's profile-aware
        # aggregation. FIFO, TurboServe, and SlackServe are singleton execution
        # paths, so force the gate off for all baselines. SlackServe Elastic SP
        # would be model parallelism for one session, not this cross-session
        # batch gate.
        if getattr(controller.scheduler, "policy_name", "motivation") in {
            "fifo",
            "turboserve",
            "slackserve",
        }:
            enable_batch_gate = False
        self._batch_gate = (
            (
                batch_gate
                if batch_gate is not None
                else MotivationBatchGate(
                    controller.scheduler.profile_provider,
                    max_wait_seconds=min(
                        self._heartbeat_interval_seconds,
                        _DEFAULT_BATCH_COALESCE_MAX_WAIT_SECONDS,
                    ),
                )
            )
            if enable_batch_gate
            else None
        )
        self._batch_gate_timer: threading.Timer | None = None
        self._batch_gate_deadline: float | None = None
        self._batch_gate_generation = 0
        self._batch_gate_wait_count = 0
        self._batch_gate_expiry_count = 0
        self._batch_gate_cancel_count = 0
        # Scheduling callbacks can be raised by dispatch/output events on
        # different worker threads, and a dispatch adapter may synchronously
        # emit another worker-free event. Serialize the bounded drain while
        # coalescing such reentrant requests instead of recursively scheduling.
        self._schedule_guard = threading.Lock()
        self._schedule_running = False
        self._schedule_requested = False
        self._schedule_force_requested = False
        self._drain_rounds_total = 0
        self._drain_limit_hits = 0
        self._drain_reentrant_events = 0
        # Production LiveKit callbacks can run on the same event-loop thread
        # that accepts session POSTs.  A 20+ session Cartesian search is
        # intentionally serialized, but it must not occupy that loop.  The
        # executor is created lazily so unit/in-process users retain the old
        # synchronous behavior unless ``defer_scheduling`` is requested.
        self._schedule_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._schedule_task_pending = False
        self._schedule_thread_ident: int | None = None
        self._schedule_closed = False
        self._schedule_force_placement_requested = False
        self._drain_last_rounds = 0
        self._lock = threading.RLock()
        self._controls: dict[str, set[str]] = {}
        self._next_release_at: dict[str, float] = {}
        # Raw controls may arrive at arbitrary times.  A single shared timer
        # releases all sessions admitted to the current phase with their
        # latest control state, so the release boundary is common without
        # forcing the input producers to synchronize.
        self._phase_pending_sessions: set[str] = set()
        self._phase_timer: threading.Timer | None = None
        self._phase_deadline: float | None = None
        self._phase_origin: float | None = None
        self._phase_generation = 0
        self._pipeline_to_session: dict[str, str] = {}
        self._leases: dict[str, _LeaseProgress] = {}
        self._job_to_lease: dict[str, str] = {}
        self._idle_wakeup_timers: dict[str, threading.Timer] = {}
        self._placement_timer: threading.Timer | None = None
        self._placement_generation = 0
        self._placement_tick_count = 0
        self._lease_sequence = 0
        self.controller.set_dispatch_callback(self._dispatch_lease)

    def register_session(self, session_id: str, *, owner_gpu: str, now: float | None = None) -> None:
        """Register one admitted HTTP session at pipeline-session creation."""

        self.controller.on_session_registered(
            session_id,
            owner_gpu=owner_gpu,
            now=self._observed(now),
        )
        with self._lock:
            self._controls.setdefault(session_id, set())
        self._ensure_placement_timer()

    def register_pipeline_session(self, session_id: str, pipeline_session_id: str) -> None:
        """Bind worker output identifiers back to an HTTP session."""

        with self._lock:
            self._pipeline_to_session[pipeline_session_id] = session_id

    def on_session_ready(self, session_id: str) -> None:
        """Start policy work after the worker has replayed pre-connect input."""
        del session_id
        self._schedule()

    def on_control_message(self, worker_id: str, session_id: str, chunk: dict[str, Any]) -> bool:
        """Consume one normalized worker control and maybe release a job."""

        del worker_id
        message_type = str(chunk.get("type", ""))
        if message_type == "stop":
            self.controller.on_session_departed(session_id, now=self._clock())
            self._cancel_phase_session(session_id)
            return False
        if message_type not in {"control_state", "control"}:
            return False

        observed_at = self._clock()
        controls = self._next_controls(session_id, chunk)
        release = bool(self.release_policy(chunk))
        if self.release_policy is release_on_control_state:
            # Action-trace replay carries the producer heartbeat/reason metadata
            # and already applies the simulator release cadence. Do not anchor
            # a second local window to the first control: traces commonly start
            # heartbeats at a fractional phase, which would otherwise drop
            # every other heartbeat and halve the achievable FPS. Browser
            # messages omit these fields and retain the local safety gate.
            trace_release_metadata = "heartbeat" in chunk or "reason" in chunk
            if not trace_release_metadata:
                release = release and self._heartbeat_window_allows(session_id, observed_at)
        if self._phase_sync_action_release:
            # Keep latest_controls current immediately, but defer creation of
            # the action Job until the next shared phase boundary.  This is
            # deliberately one update per session per phase, so intermediate
            # control transitions are coalesced without reordering sessions.
            self.controller.on_action(
                session_id,
                controls,
                now=observed_at,
                release=False,
            )
            if controls and release:
                with self._lock:
                    self._phase_pending_sessions.add(session_id)
                self._arm_phase_release(observed_at)
            elif not controls:
                self._cancel_phase_session(session_id)
        else:
            self.controller.on_action(
                session_id,
                controls,
                now=observed_at,
                # An empty state must reach the ABot service so it stops admitting
                # new model work; it never creates an action job.
                release=release and bool(controls),
            )
        phase_release = self._phase_sync_action_release and bool(controls) and release
        if (
            release
            and not self._phase_sync_action_release
            and controls
            and getattr(self.controller.scheduler, "policy_name", "motivation") == "motivation"
        ):
            # The release opens one complete heartbeat window for the latest
            # action.  A prefetched idle chunk is released only when this
            # action becomes the user's next visible work item.
            self.controller.release_idle_video(session_id, now=observed_at)
            self.controller.defer_idle_until(
                session_id,
                observed_at + self._heartbeat_interval_seconds,
            )
        if not controls:
            with self._lock:
                self._next_release_at.pop(session_id, None)
        if not controls:
            # Empty transitions do not create action jobs, but they can make
            # an idle sentinel the session's new head. Wake the policy just as
            # the simulator handles every trace event instead of waiting for an
            # unrelated completion/publication callback.
            self._schedule()
            return False
        if phase_release:
            # The actual controller submission is performed by the shared
            # phase timer. The input event itself is consumed by this bridge.
            return True
        if release:
            self._schedule()
        return True

    def _next_phase_boundary_locked(self, observed_at: float) -> float:
        """Return the next shared release boundary for one observed input."""

        if self._phase_origin is None:
            self._phase_origin = observed_at
        elapsed = max(0.0, observed_at - self._phase_origin)
        periods = math.floor(elapsed / self._heartbeat_interval_seconds) + 1
        return self._phase_origin + periods * self._heartbeat_interval_seconds

    def _arm_phase_release(self, observed_at: float) -> None:
        """Arm one timer for all sessions waiting on the current phase."""

        with self._lock:
            if not self._phase_pending_sessions or self._schedule_closed:
                return
            if self._phase_timer is not None:
                return
            deadline = self._next_phase_boundary_locked(observed_at)
            self._phase_deadline = deadline
            self._phase_generation += 1
            generation = self._phase_generation
            delay = max(1e-6, deadline - self._clock())
            timer = threading.Timer(delay, self._flush_phase_release, args=(generation,))
            timer.daemon = True
            self._phase_timer = timer
        timer.start()

    def _cancel_phase_session(self, session_id: str) -> None:
        """Remove a departed/empty session from the pending phase."""

        timer: threading.Timer | None = None
        with self._lock:
            self._phase_pending_sessions.discard(session_id)
            if not self._phase_pending_sessions and self._phase_timer is not None:
                timer = self._phase_timer
                self._phase_timer = None
                self._phase_deadline = None
                self._phase_generation += 1
        if timer is not None:
            timer.cancel()

    def _flush_phase_release(self, generation: int) -> None:
        """Release the latest action of every session at one common boundary."""

        with self._lock:
            if generation != self._phase_generation:
                return
            self._phase_timer = None
            self._phase_deadline = None
            session_ids = tuple(sorted(self._phase_pending_sessions))
            self._phase_pending_sessions.clear()
        observed_at = self._clock()
        released = False
        for session_id in session_ids:
            with self._lock:
                controls = tuple(sorted(self._controls.get(session_id, ())))
            if not controls:
                continue
            try:
                self.controller.on_action(
                    session_id,
                    controls,
                    now=observed_at,
                    release=True,
                )
            except KeyError:
                # Session teardown can race the phase timer. The departure
                # path owns cleanup; a stale phase member is simply skipped.
                continue
            released = True
            if getattr(self.controller.scheduler, "policy_name", "motivation") == "motivation":
                self.controller.release_idle_video(session_id, now=observed_at)
                self.controller.defer_idle_until(
                    session_id,
                    observed_at + self._heartbeat_interval_seconds,
                )
        if released:
            self._schedule()
        with self._lock:
            pending = bool(self._phase_pending_sessions)
        if pending:
            self._arm_phase_release(observed_at)

    def on_model_output(
        self,
        worker_id: str,
        pipeline_session_id: str,
        payload: dict[str, Any],
        session_runtime_metrics: dict[str, Any] | None = None,
    ) -> None:
        """Track output arrival after the scheduler commit boundary.

        The scheduler normally commits at the child model-compute trace.  A
        transport adapter that does not emit that trace still commits at the
        final output event as a compatibility fallback.
        """

        observed_worker_id = str(worker_id)
        if payload.get("type") != "chunk":
            if payload.get("type") == "error":
                with self._lock:
                    session_id = self._pipeline_to_session.get(pipeline_session_id)
                    lease_id = self._lease_id_for_session_locked(session_id) if session_id is not None else None
                    lease_progress = self._leases.get(lease_id) if lease_id is not None else None
                    owner_matches = self._lease_owner_matches(lease_progress, observed_worker_id)
                if session_id is not None and owner_matches:
                    self._fail_lease_for_session(session_id, str(payload.get("error", "model output failed")))
            return
        with self._lock:
            session_id = self._pipeline_to_session.get(pipeline_session_id)
            scheduler_payload = payload.get("scheduler")
            observed_job_id = (
                str(scheduler_payload.get("motivation_job_id"))
                if isinstance(scheduler_payload, dict) and scheduler_payload.get("motivation_job_id")
                else None
            )
            if observed_job_id is not None:
                # A stale output must never commit a newer lease for the same
                # session. Production ABot outputs carry the exact job ID;
                # the session scan remains only for adapters/tests that have
                # not adopted the correlation field yet.
                lease_id = self._job_to_lease.get(observed_job_id)
            else:
                lease_id = self._lease_id_for_session_locked(session_id) if session_id is not None else None
            progress = self._leases.get(lease_id) if lease_id is not None else None
            if lease_id is None or session_id is None or not self._lease_owner_matches(progress, observed_worker_id):
                return
            if observed_job_id is not None and not any(
                job.job_id == observed_job_id and job.session_id == session_id for job in progress.lease.jobs
            ):
                return
            assert progress is not None
            progress.pending_session_ids.discard(session_id)
            lease = progress.lease
            completed = not progress.pending_session_ids
            compute_committed = progress.compute_committed
            if completed:
                self._leases.pop(lease_id, None)
                for job in progress.lease.jobs:
                    self._job_to_lease.pop(job.job_id, None)
        if session_id is not None and isinstance(session_runtime_metrics, dict):
            compatibility_key = session_runtime_metrics.get("batch_compatibility_key")
            if isinstance(compatibility_key, str):
                self.controller.on_session_compatibility(
                    session_id,
                    (compatibility_key,),
                    now=self._clock(),
                )
        if not completed:
            return
        if not compute_committed:
            self.controller.on_completion(lease, completed_at=self._clock())
        self._schedule()

    def on_compute_complete(
        self,
        *,
        job_ids: Sequence[str] = (),
        session_ids: Sequence[str] = (),
        compatibility_keys: Mapping[str, str] | None = None,
        profile_timings: Sequence[Mapping[str, Any]] = (),
    ) -> bool:
        """Commit scheduler work when the child model invocation finishes.

        The child dispatch trace is emitted at the end of model compute,
        before output transport/publisher delivery, and after the child has
        cleared its own physical in-flight state.  Commit the scheduler lease
        at that boundary so generation capacity is independent of a slow
        LiveKit consumer.  Keep a small lease record until all output events
        arrive solely for job correlation and teardown handling.
        """
        normalized_job_ids = tuple(str(value) for value in job_ids if str(value))
        normalized_session_ids = tuple(str(value) for value in session_ids if str(value))
        normalized_compatibility = {
            str(session_id): str(key)
            for session_id, key in (compatibility_keys or {}).items()
            if str(session_id) and isinstance(key, str)
        }
        with self._lock:
            lease_ids: list[str] = []
            for job_id in normalized_job_ids:
                lease_id = self._job_to_lease.get(job_id)
                if lease_id is not None and lease_id not in lease_ids:
                    lease_ids.append(lease_id)
            if normalized_session_ids:
                for lease_id, progress in self._leases.items():
                    if lease_id in lease_ids:
                        continue
                    if any(session_id in progress.pending_session_ids for session_id in normalized_session_ids):
                        lease_ids.append(lease_id)
        if not lease_ids:
            return False
        observed_at = self._clock()
        # Update the policy's physical batch contract before committing the
        # lease.  The next scheduling drain must see the child's post-compute
        # KV cursor, not the value from the previous output event.
        for pipeline_session_id, compatibility_key in normalized_compatibility.items():
            with self._lock:
                scheduler_session_id = self._pipeline_to_session.get(
                    pipeline_session_id,
                    pipeline_session_id,
                )
            try:
                self.controller.on_session_compatibility(
                    scheduler_session_id,
                    (compatibility_key,),
                    now=observed_at,
                )
            except (KeyError, ValueError):
                # A trace can race session teardown; the lease/error path
                # remains authoritative for that retirement.
                logger.debug(
                    "Ignoring late Motivation compatibility trace for session=%s",
                    scheduler_session_id,
                    exc_info=True,
                )
        for timing in profile_timings:
            try:
                self.controller.record_profile_timing(
                    batch_size=int(timing["batch_size"]),
                    fidelity=str(timing["fidelity"]),
                    gpu_id=str(timing["gpu_id"]),
                    latency_seconds=float(timing["latency_seconds"]),
                    p95_seconds=(float(timing["p95_seconds"]) if timing.get("p95_seconds") is not None else None),
                )
            except (KeyError, TypeError, ValueError):
                logger.debug("Ignoring malformed online profile timing: %r", timing, exc_info=True)
        released = False
        for lease_id in lease_ids:
            with self._lock:
                progress = self._leases.get(lease_id)
                if progress is None or progress.compute_committed:
                    continue
                progress.compute_committed = True
            if progress is None:
                continue
            try:
                self.controller.on_completion(
                    progress.lease,
                    completed_at=observed_at,
                )
                released = True
            except Exception:
                with self._lock:
                    current = self._leases.get(lease_id)
                    if current is progress:
                        current.compute_committed = False
                # A late trace can race session departure/rollback.  Output
                # delivery remains responsible for the final lease commit;
                # never let diagnostic scheduling callbacks break the event
                # loop.
                logger.warning(
                    "Could not release completed Motivation GPU reservation: lease=%s",
                    lease_id,
                    exc_info=True,
                )
        if released:
            self._schedule()
        return released

    def _lease_id_for_session_locked(self, session_id: str) -> str | None:
        """Find a pending lease for a session while holding ``self._lock``."""
        return next(
            (
                candidate_id
                for candidate_id, progress in self._leases.items()
                if session_id in progress.pending_session_ids
            ),
            None,
        )

    @staticmethod
    def _lease_owner_matches(progress: _LeaseProgress | None, worker_id: str) -> bool:
        """Ignore delayed source output after a progressive route handoff."""
        if progress is None:
            return False
        owner = progress.lease.candidate.gpu_id
        if owner is None:
            return True
        owner_name = str(owner)
        if owner_name == worker_id:
            return True
        # Unit/in-process integrations historically used ``gpu-N`` while the
        # process transport reports its logical owner as ``worker-N``. Treat
        # those stable aliases as one route, but reject every other mismatch.
        owner_suffix = owner_name.removeprefix("gpu-").removeprefix("worker-")
        worker_suffix = worker_id.removeprefix("gpu-").removeprefix("worker-")
        return owner_suffix == worker_suffix

    def on_dispatch_failed(
        self,
        *,
        job_ids: Sequence[str] = (),
        session_ids: Sequence[str] = (),
        error: str = "physical batch dispatch failed",
    ) -> None:
        """Rollback a lease rejected asynchronously by an isolated worker."""
        with self._lock:
            lease_id = next(
                (self._job_to_lease[job_id] for job_id in job_ids if job_id in self._job_to_lease),
                None,
            )
            if lease_id is None:
                lease_id = next(
                    (
                        candidate_id
                        for candidate_id, progress in self._leases.items()
                        if any(session_id in progress.pending_session_ids for session_id in session_ids)
                    ),
                    None,
                )
        if lease_id is not None:
            self._fail_lease(lease_id, error)

    def _fail_lease_for_session(self, session_id: str, error: str) -> None:
        with self._lock:
            lease_id = next(
                (
                    candidate_id
                    for candidate_id, progress in self._leases.items()
                    if session_id in progress.pending_session_ids
                ),
                None,
            )
        if lease_id is not None:
            self._fail_lease(lease_id, error)

    def _fail_lease(self, lease_id: str, error: str) -> None:
        with self._lock:
            progress = self._leases.pop(lease_id, None)
            if progress is None:
                return
            for job in progress.lease.jobs:
                if self._job_to_lease.get(job.job_id) == lease_id:
                    self._job_to_lease.pop(job.job_id, None)
        if not progress.compute_committed:
            try:
                self.controller.scheduler.rollback_reservation(progress.lease.candidate, now=self._clock())
            except Exception:
                # A departure may have already released the policy state. Do
                # not turn a late child failure into another serving exception.
                logger.warning("Could not rollback failed Motivation lease %s", lease_id, exc_info=True)
        # A trace can depart while its already-materialized output is still
        # draining through LiveKit. That is an expected retirement race, not a
        # serving failure; keep genuine model/transport errors at warning level.
        if _is_expected_departure_error(error):
            logger.info("Motivation physical batch retired after session departure: lease=%s", lease_id)
        else:
            logger.warning("Motivation physical batch failed: lease=%s error=%s", lease_id, error)
        # Leave the job pending for the next external control/timer event. An
        # immediate reschedule here would select the same failing candidate
        # again in a tight loop and could hide the rollback in a replacement
        # lease before callers observe the failure.

    def on_chunk_published(
        self,
        worker_id: str,
        session_id: str,
        frames: int,
        first_frame_at: float | None = None,
    ) -> None:
        """Wake idle scheduling after a generated chunk reaches the publisher."""
        del worker_id, frames, first_frame_at
        self._schedule()
        try:
            state = self.controller.scheduler.session(session_id)
        except KeyError:
            return
        remaining = max(0.0, state.idle_video_remaining_seconds)
        if remaining <= 1e-9:
            self._schedule()
            return
        with self._lock:
            previous = self._idle_wakeup_timers.pop(session_id, None)
            if previous is not None:
                previous.cancel()
            timer = threading.Timer(remaining, self._idle_wakeup, args=(session_id,))
            timer.daemon = True
            self._idle_wakeup_timers[session_id] = timer
            timer.start()

    def _idle_wakeup(self, session_id: str) -> None:
        """Re-run policy after the published idle chunk's playback duration."""
        with self._lock:
            self._idle_wakeup_timers.pop(session_id, None)
        self._schedule()

    def on_session_departed(self, session_id: str, *, now: float | None = None) -> None:
        """Stop future policy work while allowing an in-flight lease to drain."""

        self.controller.on_session_departed(session_id, now=self._observed(now))
        # A queued/physical lease cannot complete after its transport session
        # has departed. Roll it back immediately so GPU memory and in-flight
        # jobs are not stranded until a later scheduler event.
        self._fail_lease_for_session(session_id, _SESSION_DEPARTED_ERROR)
        self._cancel_batch_gate()
        self._cancel_phase_session(session_id)
        with self._lock:
            timer = self._idle_wakeup_timers.pop(session_id, None)
            if timer is not None:
                timer.cancel()
            # Keep the pipeline mapping until an in-flight output can commit
            # its reservation. The runtime owns final mapping cleanup.
            self._controls.pop(session_id, None)
            self._next_release_at.pop(session_id, None)
        # A departing session may have been the only candidate holding the
        # collection timer; immediately reconsider any other pending action.
        self._schedule()

    def close(self) -> None:
        """Close timers, deferred scheduling, and controller resources."""

        self._cancel_batch_gate()
        with self._lock:
            phase_timer = self._phase_timer
            self._phase_timer = None
            self._phase_deadline = None
            self._phase_pending_sessions.clear()
            self._phase_generation += 1
        if phase_timer is not None:
            phase_timer.cancel()
        with self._lock:
            timers = tuple(self._idle_wakeup_timers.values())
            self._idle_wakeup_timers.clear()
        for timer in timers:
            timer.cancel()
        with self._schedule_guard:
            self._schedule_closed = True
            schedule_executor = self._schedule_executor
            self._schedule_executor = None
        self._cancel_placement_timer()
        if schedule_executor is not None:
            # ``close`` normally runs on the LiveKit/event-loop thread.  Be
            # defensive for a dispatch callback that closes the bridge from
            # inside the scheduling worker itself, where waiting would
            # deadlock the executor.
            wait = threading.get_ident() != self._schedule_thread_ident
            schedule_executor.shutdown(wait=wait, cancel_futures=True)
        self.controller.close()

    def _dispatch_lease(self, lease: DispatchLease) -> None:
        payloads = tuple(
            (
                job.session_id,
                {
                    "type": "control_state",
                    "controls": list(job.controls),
                    "motivation": {
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "batch_size": lease.candidate.batch_size,
                        "fidelity": lease.candidate.fidelity,
                        "one_shot": True,
                        "gpu_id": lease.candidate.gpu_id,
                    },
                },
            )
            for job in lease.jobs
        )
        if not payloads:
            return
        with self._lock:
            self._lease_sequence += 1
            lease_id = f"lease:{self._lease_sequence:08d}"
            self._leases[lease_id] = _LeaseProgress(
                lease=lease,
                pending_session_ids={session_id for session_id, _ in payloads},
            )
            for job in lease.jobs:
                self._job_to_lease[job.job_id] = lease_id
        try:
            self.dispatch(lease, payloads)
        except Exception:
            with self._lock:
                self._leases.pop(lease_id, None)
                for job in lease.jobs:
                    if self._job_to_lease.get(job.job_id) == lease_id:
                        self._job_to_lease.pop(job.job_id, None)
            # A transport can disappear between candidate validation and the
            # parent queue write while a browser tears down. Keep the failure
            # visible at the policy boundary instead of silently losing it.
            logger.exception(
                "Motivation dispatch failed: lease=%s sessions=%s gpu=%s",
                lease_id,
                [session_id for session_id, _ in payloads],
                lease.candidate.gpu_id,
            )
            raise

    def schedule_wakeup(self) -> None:
        """Retry the policy after an external event completes."""
        self._schedule()

    def _schedule(
        self,
        *,
        force_batch_gate: bool = False,
        force_placement: bool = False,
    ) -> None:
        """Request a scheduling drain, optionally outside the event loop."""
        if self._defer_scheduling:
            with self._schedule_guard:
                if self._schedule_closed:
                    return
                self._schedule_requested = True
                self._schedule_force_requested |= force_batch_gate
                self._schedule_force_placement_requested |= force_placement
                if self._schedule_task_pending:
                    return
                if self._schedule_executor is None:
                    self._schedule_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="telefuser-motivation-dispatch",
                    )
                executor = self._schedule_executor
                self._schedule_task_pending = True
            try:
                executor.submit(self._run_deferred_schedule)
            except RuntimeError:
                # A concurrent close can shut down the executor between the
                # guarded submit and the call.  Leave the bridge closed and
                # let runtime teardown finish without surfacing a callback
                # error to LiveKit.
                with self._schedule_guard:
                    self._schedule_task_pending = False
                return
            return
        self._drain_schedule(
            force_batch_gate=force_batch_gate,
            force_placement=force_placement,
        )

    def _run_deferred_schedule(self) -> None:
        """Drain coalesced requests on the bridge's single worker thread."""
        with self._schedule_guard:
            self._schedule_thread_ident = threading.get_ident()
        try:
            while True:
                with self._schedule_guard:
                    if self._schedule_closed:
                        self._schedule_task_pending = False
                        return
                    force = self._schedule_force_requested
                    force_placement = self._schedule_force_placement_requested
                    self._schedule_requested = False
                    self._schedule_force_requested = False
                    self._schedule_force_placement_requested = False
                try:
                    self._drain_schedule(
                        force_batch_gate=force,
                        force_placement=force_placement,
                    )
                except Exception:
                    # Scheduling callbacks are best effort; the next worker
                    # event can retry after a transient transport/state race.
                    logger.exception("Deferred Motivation scheduling callback failed")
                with self._schedule_guard:
                    if self._schedule_closed:
                        self._schedule_task_pending = False
                        return
                    if (
                        self._schedule_requested
                        or self._schedule_force_requested
                        or self._schedule_force_placement_requested
                    ):
                        continue
                    self._schedule_task_pending = False
                    return
        finally:
            with self._schedule_guard:
                if self._schedule_thread_ident == threading.get_ident():
                    self._schedule_thread_ident = None

    def _drain_schedule(
        self,
        *,
        force_batch_gate: bool = False,
        force_placement: bool = False,
    ) -> None:
        """Drain immediately runnable leases without allowing reentrant storms.

        A controller call reserves at most one GPU slot.  On a worker/action
        event, repeatedly invoke it while newly selected leases can start now;
        the number of rounds is bounded by the configured GPU count.  A
        singleton batch gate remains a hard stop for that round, so the drain
        never turns profile-driven aggregation into a busy loop.  Callbacks
        that arrive while dispatch is in progress are coalesced and observed
        by the next round.
        """
        with self._schedule_guard:
            if self._schedule_running:
                self._schedule_requested = True
                self._schedule_force_requested |= force_batch_gate
                self._schedule_force_placement_requested |= force_placement
                self._drain_reentrant_events += 1
                return
            self._schedule_running = True

        rounds = 0
        force = force_batch_gate
        placement = force_placement
        try:
            limit = self._immediate_drain_limit()
            while rounds < limit:
                rounds += 1
                lease = self._schedule_round(
                    force_batch_gate=force,
                    force_placement=placement,
                )
                force = False
                placement = False
                with self._schedule_guard:
                    requested = self._schedule_requested
                    force = self._schedule_force_requested
                    placement = self._schedule_force_placement_requested
                    self._schedule_requested = False
                    self._schedule_force_requested = False
                    self._schedule_force_placement_requested = False
                # A successful lease reserves one GPU timeline, so another
                # round can only fill a different currently-free slot.  If no
                # lease was produced, retry once only when a reentrant event
                # was coalesced during the round; otherwise a gate/no-work
                # result should return and let its timer/event wake us later.
                if lease is None and not requested:
                    break
            if rounds >= limit and (lease is not None or requested):
                with self._schedule_guard:
                    self._drain_limit_hits += 1
                logger.debug("Motivation immediate drain reached bound: rounds=%d", limit)
        finally:
            with self._schedule_guard:
                self._drain_rounds_total += rounds
                self._drain_last_rounds = rounds
                # Do not recurse after the bound. A later worker event will
                # retry; dropping the coalesced bit here guarantees that a
                # pathological synchronous callback cannot spin indefinitely.
                self._schedule_requested = False
                self._schedule_force_requested = False
                self._schedule_force_placement_requested = False
                self._schedule_running = False

    def _schedule_round(
        self,
        *,
        force_batch_gate: bool,
        force_placement: bool,
    ) -> DispatchLease | None:
        """Run one policy search/dispatch round and return its lease, if any."""
        observed_at = self._clock()
        try:
            if not force_batch_gate and not force_placement and self._defer_singleton_action(observed_at):
                return None
            lease = self.controller.schedule_once(
                now=observed_at,
                run_placement=force_placement,
            )
        except Exception:
            logger.exception("Motivation scheduling callback failed")
            return None
        if lease is not None:
            self._cancel_batch_gate()
            logger.debug(
                "Motivation lease dispatched: jobs=%s gpu=%s fidelity=%s",
                len(lease.jobs),
                lease.candidate.gpu_id,
                lease.candidate.fidelity,
            )
        return lease

    def _immediate_drain_limit(self) -> int:
        """Return a finite round bound based on the registered GPU count."""
        try:
            gpu_count = len(self.controller.scheduler.gpus())
        except (AttributeError, TypeError):
            gpu_count = 1
        return max(1, gpu_count)

    def _defer_singleton_action(self, observed_at: float) -> bool:
        """Arm a profile-derived gate before dispatching a singleton action.

        The gate is deliberately action-only. Idle sentinels, remote migration
        candidates, busy GPUs, and candidates whose predicted slack would be
        exhausted by the wait are dispatched through the normal controller
        path. A single deadline is retained across input updates so repeated
        heartbeats cannot postpone a pending action indefinitely.
        """
        gate = self._batch_gate
        if gate is None:
            return False
        scheduler = self.controller.scheduler
        pending_actions = tuple(
            state
            for state in scheduler.sessions()
            if not state.departed and state.pending_action is not None and state.in_flight is None
        )
        if not pending_actions:
            self._cancel_batch_gate()
            return False
        # The gate only has value for a true singleton action.  In the common
        # full-trace startup burst many actions are ready together; checking
        # that cardinality before the exhaustive candidate search avoids a
        # redundant search that would be discarded by
        # ``_has_other_pending_actions`` below anyway.
        if len(pending_actions) > 1:
            self._cancel_batch_gate()
            return False
        try:
            pending_migrations = self.controller.pending_migration_sessions()
            search_at = max(observed_at, scheduler.current_time)
            blocked_migrations = self.controller.blocked_migration_sessions(now=search_at)
            if self.controller.scheduler.policy_name == "motivation":
                candidate = self.controller.find_compute_candidate(
                    now=search_at,
                    include_wait=False,
                    exclude_session_ids=pending_migrations,
                )
            else:
                candidate = scheduler.find_best(
                    now=search_at,
                    include_wait=False,
                    allow_migrations=True,
                    exclude_session_ids=pending_migrations,
                    blocked_migration_session_ids=blocked_migrations,
                )
        except (AttributeError, KeyError, ValueError):
            # A transient state/version race is handled by the controller's
            # regular search path; never let the optional gate block service.
            return False
        if candidate is None:
            return self._batch_gate_is_armed(search_at)
        if not self._candidate_is_singleton_action(candidate, search_at):
            self._cancel_batch_gate()
            return False
        role = getattr(scheduler, "worker_role", None)
        if callable(role) and candidate.gpu_id is not None and role(candidate.gpu_id) == "fast":
            # Fast-response workers never wait for a batch partner.
            self._cancel_batch_gate()
            return False
        # A gate is only useful when this is the sole pending action. If an
        # independent action is already ready, dispatch immediately and let
        # the bounded drain fill the other free GPU(s); delaying it would make
        # a global singleton gate strand capacity for no aggregation benefit.
        if self._has_other_pending_actions(candidate.session_ids):
            self._cancel_batch_gate()
            return False
        assert candidate.gpu_id is not None
        try:
            wait_seconds = gate.wait_seconds(
                gpu_id=candidate.gpu_id,
                fidelity=candidate.fidelity,
            )
            # Keep a custom gate bounded by the bridge's one-heartbeat release
            # period as well as the default gate's profile cap.
            wait_seconds = min(wait_seconds, self._heartbeat_interval_seconds)
        except (KeyError, ValueError, TypeError):
            logger.debug("Motivation batch gate profile lookup failed", exc_info=True)
            wait_seconds = 0.0
        if wait_seconds <= _EPSILON or not self._batch_wait_preserves_slack(candidate, wait_seconds):
            self._cancel_batch_gate()
            return False
        with self._lock:
            deadline = self._batch_gate_deadline
        if deadline is not None and search_at >= deadline - _EPSILON:
            self._cancel_batch_gate()
            return False
        self._arm_batch_gate(search_at, wait_seconds)
        return True

    def _has_other_pending_actions(self, selected_session_ids: Sequence[str]) -> bool:
        """Return whether another session can provide action work now.

        An existing runnable action on another session is enough reason to
        dispatch and drain immediately rather than holding a global singleton
        gate. Idle batch fillers do not cancel the gate by themselves.
        """
        selected = set(selected_session_ids)
        return any(
            not state.departed
            and state.session_id not in selected
            and state.pending_action is not None
            and state.in_flight is None
            for state in self.controller.scheduler.sessions()
        )

    def _candidate_is_singleton_action(self, candidate: Any, observed_at: float) -> bool:
        """Check that a candidate is an immediately executable action B1."""
        if candidate.wait or candidate.batch_size != 1 or candidate.migration_count:
            return False
        if candidate.gpu_id is None or candidate.fidelity is None:
            return False
        ready_now = getattr(self.controller.scheduler, "candidate_ready_now", None)
        if callable(ready_now):
            if not ready_now(candidate, now=observed_at):
                return False
        elif candidate.start_at > observed_at + _EPSILON:
            return False
        session_id = candidate.session_ids[0]
        job_id = candidate.job_ids[0]
        try:
            state = self.controller.scheduler.session(session_id)
        except KeyError:
            return False
        job = state.ready_job(include_idle=True)
        return job is not None and job.job_id == job_id and job.kind == "action"

    def _batch_wait_preserves_slack(self, candidate: Any, wait_seconds: float) -> bool:
        """Reject a gate if waiting would make any active session unsafe.

        The wait delays playback for every session, not only the singleton
        candidate. Check the complete projected system state so a near-deadline
        unselected session can force immediate dispatch.
        """
        for state in self.controller.scheduler.sessions():
            if state.departed or not state.playback_active:
                continue
            projected = candidate.projected_slack.get(state.session_id)
            if projected is None or projected - wait_seconds <= _EPSILON:
                return False
            if state.slack_seconds - wait_seconds <= _EPSILON:
                return False
        return True

    def _arm_batch_gate(self, observed_at: float, wait_seconds: float) -> None:
        """Arm or tighten the singleton gate timer without extending its deadline."""
        desired_deadline = observed_at + wait_seconds
        old_timer: threading.Timer | None = None
        with self._lock:
            current_deadline = self._batch_gate_deadline
            if current_deadline is not None and current_deadline > observed_at + _EPSILON:
                deadline = min(current_deadline, desired_deadline)
            else:
                deadline = desired_deadline
            if (
                self._batch_gate_timer is not None
                and current_deadline is not None
                and abs(current_deadline - deadline) <= _EPSILON
            ):
                return
            old_timer = self._batch_gate_timer
            self._batch_gate_generation += 1
            generation = self._batch_gate_generation
            self._batch_gate_deadline = deadline
            self._batch_gate_wait_count += 1
            timer = threading.Timer(
                max(0.0, deadline - observed_at),
                self._batch_gate_wakeup,
                args=(generation,),
            )
            timer.daemon = True
            self._batch_gate_timer = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    def _batch_gate_wakeup(self, generation: int) -> None:
        """Retry scheduling once the profile-derived collection window expires."""
        with self._lock:
            if generation != self._batch_gate_generation:
                return
            self._batch_gate_timer = None
            self._batch_gate_deadline = None
            self._batch_gate_expiry_count += 1
        self._schedule(force_batch_gate=True)

    def _ensure_placement_timer(self) -> None:
        """Start the periodic stage-one placement tick once per bridge."""
        interval = self._placement_interval_seconds
        if interval is None:
            return
        with self._lock:
            if self._placement_timer is not None or self._schedule_closed:
                return
            self._placement_generation += 1
            generation = self._placement_generation
            timer = threading.Timer(interval, self._placement_tick, args=(generation,))
            timer.daemon = True
            self._placement_timer = timer
        timer.start()

    def _placement_tick(self, generation: int) -> None:
        """Run one joint placement/compute wakeup, then re-arm the timer."""
        with self._lock:
            if generation != self._placement_generation or self._schedule_closed:
                return
            self._placement_timer = None
            self._placement_tick_count += 1
        # Production uses deferred scheduling, so no action/model callback
        # waits for this global placement pass.
        self._schedule(force_placement=True)
        self._ensure_placement_timer()

    def _batch_gate_is_armed(self, observed_at: float) -> bool:
        with self._lock:
            return (
                self._batch_gate_timer is not None
                and self._batch_gate_deadline is not None
                and observed_at < self._batch_gate_deadline - _EPSILON
            )

    def _cancel_batch_gate(self) -> None:
        """Cancel a pending collection timer and invalidate its callback."""
        with self._lock:
            self._batch_gate_generation += 1
            timer = self._batch_gate_timer
            self._batch_gate_timer = None
            self._batch_gate_deadline = None
            if timer is not None:
                self._batch_gate_cancel_count += 1
        if timer is not None:
            timer.cancel()

    def _cancel_placement_timer(self) -> None:
        """Stop the periodic placement callback during bridge teardown."""
        with self._lock:
            self._placement_generation += 1
            timer = self._placement_timer
            self._placement_timer = None
        if timer is not None:
            timer.cancel()

    def snapshot(self) -> dict[str, Any]:
        """Return bounded policy state for diagnosing scheduling progress."""
        with self._lock:
            leases = {
                lease_id: {
                    "session_ids": sorted(progress.pending_session_ids),
                    "job_ids": [job.job_id for job in progress.lease.jobs],
                    "gpu_id": progress.lease.candidate.gpu_id,
                    "fidelity": progress.lease.candidate.fidelity,
                    "reserved_at": progress.lease.reserved_at,
                    "compute_committed": progress.compute_committed,
                }
                for lease_id, progress in self._leases.items()
            }
            controls = {session_id: sorted(values) for session_id, values in self._controls.items()}
            next_release_at = dict(self._next_release_at)
            batch_gate_deadline = self._batch_gate_deadline
            batch_gate_armed = self._batch_gate_timer is not None and batch_gate_deadline is not None
            batch_gate_stats = {
                "enabled": self._batch_gate is not None,
                "armed": batch_gate_armed,
                "deadline": batch_gate_deadline,
                "wait_count": self._batch_gate_wait_count,
                "expiry_count": self._batch_gate_expiry_count,
                "cancel_count": self._batch_gate_cancel_count,
            }
            placement_stats = {
                "enabled": self._placement_interval_seconds is not None,
                "interval_seconds": self._placement_interval_seconds,
                "tick_count": self._placement_tick_count,
                "armed": self._placement_timer is not None,
            }
            phase_stats = {
                "enabled": self._phase_sync_action_release,
                "interval_seconds": self._heartbeat_interval_seconds,
                "pending_sessions": len(self._phase_pending_sessions),
                "deadline": self._phase_deadline,
                "armed": self._phase_timer is not None,
            }
        with self._schedule_guard:
            immediate_drain_stats = {
                "running": self._schedule_running,
                "rounds_total": self._drain_rounds_total,
                "last_rounds": self._drain_last_rounds,
                "limit_hits": self._drain_limit_hits,
                "reentrant_events": self._drain_reentrant_events,
            }
        if batch_gate_armed and batch_gate_deadline is not None:
            batch_gate_stats["remaining_seconds"] = max(0.0, batch_gate_deadline - self._clock())
        else:
            batch_gate_stats["remaining_seconds"] = 0.0
        sessions = {}
        for state in self.controller.scheduler.sessions():
            sessions[state.session_id] = {
                "owner_gpu": state.owner_gpu,
                "departed": state.departed,
                "pending_action": state.pending_action.job_id if state.pending_action else None,
                "pending_action_queue": [job.job_id for job in state.pending_action_queue],
                "pending_action_count": state.pending_action_count,
                "pending_action_slots": state.pending_action_slots,
                "pending_idle": state.pending_idle.job_id if state.pending_idle else None,
                "in_flight": state.in_flight.job_id if state.in_flight else None,
                "latest_controls": list(state.latest_controls),
                "state_version": state.state_version,
                "slack_seconds": state.slack_seconds,
                "quality_ema": state.quality_ema,
                "action_seen": state.action_seen,
                "idle_not_before": state.idle_not_before,
                "idle_video_held": state.idle_video_held,
                "idle_video_release_requested": state.idle_video_release_requested,
                "migration_target_gpu": state.migration_target_gpu,
            }
        migration_manager = self.controller.migration_manager
        gpu_states = [
            {
                "gpu_id": gpu.gpu_id,
                "free_at": gpu.free_at,
                "memory_free_gb": gpu.memory_free_gb,
                "reserved_memory_gb": gpu.reserved_memory_gb,
                "available": gpu.available,
                "version": gpu.version,
            }
            for gpu in self.controller.scheduler.gpus()
        ]
        return {
            "epoch": self.controller.scheduler.epoch,
            "current_time": self.controller.scheduler.current_time,
            "policy_name": self.controller.scheduler.policy_name,
            "gpus": gpu_states,
            "leases": leases,
            "sessions": sessions,
            "controls": controls,
            "next_release_at": next_release_at,
            "batch_gate": batch_gate_stats,
            "phase_sync": phase_stats,
            "placement": placement_stats,
            "immediate_drain": immediate_drain_stats,
            "diagnostics": self.controller.diagnostics_snapshot(),
            "active_migrations": [
                {
                    "session_id": record.request.session_id,
                    "source_gpu": record.request.source_gpu,
                    "target_gpu": record.request.target_gpu,
                    "state": record.state,
                }
                for record in (migration_manager.active() if migration_manager is not None else ())
            ],
        }

    def _heartbeat_window_allows(self, session_id: str, observed_at: float) -> bool:
        """Release the first input immediately, then at most once per heartbeat."""
        with self._lock:
            next_release_at = self._next_release_at.get(session_id)
            if next_release_at is not None and observed_at < next_release_at - 1e-9:
                return False
            self._next_release_at[session_id] = observed_at + self._heartbeat_interval_seconds
            return True

    def _next_controls(self, session_id: str, chunk: dict[str, Any]) -> tuple[str, ...]:
        with self._lock:
            controls = self._controls.setdefault(session_id, set())
            message_type = str(chunk.get("type", ""))
            if message_type == "control_state":
                values = chunk.get("controls", [])
                controls.clear()
                if isinstance(values, list):
                    controls.update(str(value) for value in values if str(value))
            elif message_type == "control":
                value = str(chunk.get("control", chunk.get("key", "")))
                event = str(chunk.get("event") or chunk.get("action") or "press").lower()
                if event == "press" and value:
                    controls.add(value)
                elif event in {"release", "up"}:
                    controls.discard(value)
                elif event in {"reset", "reset_pose"}:
                    controls.clear()
            return tuple(sorted(controls))

    def _observed(self, now: float | None) -> float:
        return self._clock() if now is None else now
