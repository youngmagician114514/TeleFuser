"""Runtime bridge from LiveKit events to the motivation policy core.

The controller is intentionally opt-in.  Existing TeleFuser services keep
their worker-local scheduling behavior until a caller supplies this bridge and
a worker dispatch callback.  This makes the migration from heuristic serving
to the global policy incremental and testable.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .migration_hysteresis import MigrationCooldownPolicy
from .model_contracts import BatchCompatibilityProvider
from .motivation_diagnostics import MotivationDiagnosticsSink, MotivationDispatchSummary
from .motivation_scheduler import (
    EPSILON,
    ActionJob,
    DispatchCandidate,
    GpuSchedulingState,
    MigrationEstimator,
    MotivationScheduler,
    MotivationSchedulerConfig,
    SessionSchedulingState,
    load_motivation_profiles_csv,
)
from .profile_quality import DEFAULT_QUALITY_REFERENCE_FIDELITY
from .session_state_transfer import (
    SessionStateTransferBackend,
    SessionStateTransferManager,
    SessionStateTransferRecord,
    SessionStateTransferRequest,
)


@dataclass(frozen=True)
class DispatchLease:
    """Reserved policy decision handed to a worker executor."""

    candidate: DispatchCandidate
    jobs: tuple[ActionJob, ...]
    reserved_at: float


DispatchCallback = Callable[[DispatchLease], None]
DispatchOwnerResolver = Callable[[str], str | None]
SessionStateTransferBackendFactory = Callable[[SessionStateTransferRequest], SessionStateTransferBackend]
SearchExecutor = concurrent.futures.Executor


class MotivationRuntimeController:
    """Connect event callbacks, global search, migration, and execution.

    ``schedule_once`` is safe to call from an event loop or a background
    scheduler thread.  Independent sessions in one candidate can start their
    migrations together; the backend keeps duplicate requests for a single
    session serialized.  FIFO bypasses that path and keeps every session on
    its admitted owner.
    """

    def __init__(
        self,
        scheduler: MotivationScheduler,
        *,
        dispatch: DispatchCallback,
        migration_manager: SessionStateTransferManager | None = None,
        migration_backend_factory: SessionStateTransferBackendFactory | None = None,
        migration_policy: MigrationCooldownPolicy | None = None,
        dispatch_owner_resolver: DispatchOwnerResolver | None = None,
        search_executor: SearchExecutor | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.scheduler = scheduler
        self.dispatch = dispatch
        self.migration_manager = migration_manager
        self.migration_backend_factory = migration_backend_factory
        self.migration_policy = migration_policy
        # FIFO is a deliberately static baseline.  Keep the controller object
        # reusable for the execution bridge, but remove all migration inputs at
        # this boundary so a FIFO run cannot accidentally start a Motivation
        # state-transfer path supplied by a caller or runtime bootstrap.
        self._fifo_mode = scheduler.policy_name == "fifo"
        if self._fifo_mode:
            self.migration_manager = None
            self.migration_backend_factory = None
            self.migration_policy = None
        self._dispatch_owner_resolver = dispatch_owner_resolver
        self._search_executor = search_executor
        self._owns_search_executor = False
        self._clock = clock
        self._migration_wakeup: Callable[[], None] | None = None
        self._lock = threading.RLock()

    def set_dispatch_callback(self, dispatch: DispatchCallback) -> None:
        """Replace the execution callback owned by a runtime integration.

        The policy controller is useful on its own, but a LiveKit runtime may
        need to install its worker-pool adapter after constructing the policy
        from an offline profile. Replacing the callback is synchronized with
        reservation/dispatch and does not change scheduler state.
        """
        if not callable(dispatch):
            raise TypeError("dispatch callback must be callable")
        with self._lock:
            self.dispatch = dispatch

    def set_migration_wakeup_callback(self, callback: Callable[[], None] | None) -> None:
        """Install a callback that retries scheduling after async migration."""
        if callback is not None and not callable(callback):
            raise TypeError("migration wakeup callback must be callable or None")
        with self._lock:
            self._migration_wakeup = callback

    def set_dispatch_owner_resolver(self, resolver: DispatchOwnerResolver | None) -> None:
        """Install the physical worker-route lookup used before reservation."""
        if resolver is not None and not callable(resolver):
            raise TypeError("dispatch owner resolver must be callable or None")
        with self._lock:
            self._dispatch_owner_resolver = resolver

    @classmethod
    def from_offline_table(
        cls,
        profile_path: str | Path,
        *,
        gpu_states: Iterable[GpuSchedulingState],
        dispatch: DispatchCallback,
        scheduler_config: MotivationSchedulerConfig | None = None,
        migration_estimator: MigrationEstimator | None = None,
        migration_manager: SessionStateTransferManager | None = None,
        migration_backend_factory: SessionStateTransferBackendFactory | None = None,
        migration_policy: MigrationCooldownPolicy | None = None,
        dispatch_owner_resolver: DispatchOwnerResolver | None = None,
        search_executor: SearchExecutor | None = None,
        diagnostics: MotivationDiagnosticsSink | None = None,
        clock: Callable[[], float] = time.monotonic,
        batch_compatibility_provider: BatchCompatibilityProvider | None = None,
        normalize_quality: bool = True,
        quality_reference_fidelity: str = DEFAULT_QUALITY_REFERENCE_FIDELITY,
        batch_invariant_quality: bool = True,
    ) -> "MotivationRuntimeController":
        """Build an opt-in controller from the measured offline profile CSV."""
        policy_config = scheduler_config or MotivationSchedulerConfig()
        normalized_policy = str(policy_config.policy_name).strip().lower()
        profile_max_batch_size = (
            1
            if normalized_policy in {"fifo", "turboserve", "slackserve", "slackserver"}
            else policy_config.max_batch_size
        )
        profile_table = load_motivation_profiles_csv(
            profile_path,
            max_batch_size=profile_max_batch_size,
            normalize_quality=normalize_quality,
            quality_reference_fidelity=quality_reference_fidelity,
            batch_invariant_quality=batch_invariant_quality,
        )
        scheduler = MotivationScheduler(
            profile_table,
            config=policy_config,
            migration_estimator=migration_estimator,
            diagnostics=diagnostics,
            clock=clock,
            batch_compatibility_provider=batch_compatibility_provider,
        )
        registered = 0
        for gpu_state in gpu_states:
            scheduler.add_gpu(gpu_state)
            registered += 1
        if registered == 0:
            raise ValueError("at least one GPU state is required")
        return cls(
            scheduler,
            dispatch=dispatch,
            migration_manager=migration_manager,
            migration_backend_factory=migration_backend_factory,
            migration_policy=migration_policy,
            dispatch_owner_resolver=dispatch_owner_resolver,
            search_executor=search_executor,
            clock=clock,
        )

    def on_gpu_registered(
        self,
        gpu_id: str,
        *,
        memory_free_gb: float,
        node_id: str = "node-0",
        endpoint_address: str | None = None,
        endpoint_port: int | None = None,
        free_at: float = 0.0,
        available: bool = True,
        version: int = 0,
    ) -> GpuSchedulingState:
        """Register one GPU at the worker-start boundary."""
        state = GpuSchedulingState(
            gpu_id=gpu_id,
            node_id=node_id,
            endpoint_address=endpoint_address,
            endpoint_port=endpoint_port,
            free_at=free_at,
            memory_free_gb=memory_free_gb,
            available=available,
            version=version,
        )
        self.scheduler.add_gpu(state)
        return state

    def on_session_registered(
        self,
        session_id: str,
        *,
        owner_gpu: str,
        now: float | None = None,
        slack_seconds: float | None = None,
        quality: float | None = None,
        compatibility_key: Iterable[object] = (),
        active: bool = True,
    ) -> SessionSchedulingState:
        """Register a retained session at the runtime event boundary."""
        return self.scheduler.register_session(
            session_id,
            owner_gpu=owner_gpu,
            now=self._observed(now),
            slack_seconds=slack_seconds,
            quality=quality,
            compatibility_key=compatibility_key,
            active=active,
        )

    def on_session_departed(self, session_id: str, *, now: float | None = None) -> None:
        """Remove future policy work while retaining any in-flight job."""
        observed_at = self._observed(now)
        self.scheduler.mark_departed(session_id, now=observed_at)
        if self.migration_policy is not None:
            self.migration_policy.forget(session_id)

    def on_action(
        self,
        session_id: str,
        controls: Iterable[str],
        *,
        now: float | None = None,
        release: bool = True,
    ) -> tuple[ActionJob | None, bool]:
        """Forward one action update and preserve empty-to-nonempty semantics."""
        return self.scheduler.submit_action(
            session_id,
            controls,
            now=self._observed(now),
            release=release,
        )

    def defer_idle_until(self, session_id: str, not_before: float) -> None:
        """Keep idle prefetch behind the action heartbeat boundary."""
        self.scheduler.defer_idle_until(session_id, not_before)

    def release_idle_video(self, session_id: str, *, now: float | None = None) -> None:
        """Release a held idle chunk when a new action resumes the stream."""
        self.scheduler.release_idle_video(session_id, now=self._observed(now))

    def on_gpu_update(
        self,
        gpu_id: str,
        *,
        free_at: float | None = None,
        memory_free_gb: float | None = None,
        available: bool | None = None,
        now: float | None = None,
    ) -> None:
        """Publish worker timing facts and invalidate stale searches."""
        self.scheduler.update_gpu(
            gpu_id,
            free_at=free_at,
            memory_free_gb=memory_free_gb,
            available=available,
            now=self._observed(now),
        )

    def on_migration_ready(
        self,
        session_id: str,
        *,
        target_gpu: str,
        ready_at: float,
        now: float | None = None,
    ) -> None:
        """Publish an externally observed migration-ready timestamp."""
        self.scheduler.set_migration_ready(
            session_id,
            target_gpu=target_gpu,
            ready_at=ready_at,
            now=self._observed(now),
        )

    def on_session_compatibility(
        self,
        session_id: str,
        compatibility_key: Iterable[object],
        *,
        now: float | None = None,
    ) -> None:
        """Forward worker-reported KV/layout compatibility to the policy."""
        self.scheduler.update_session_compatibility(
            session_id,
            compatibility_key,
            now=self._observed(now),
        )

    def search_async(
        self,
        *,
        now: float | None = None,
        wait_seconds: float = 0.0,
    ) -> concurrent.futures.Future[DispatchCandidate | None]:
        """Search in a background executor while the GPU runs another lease.

        The returned future contains only a snapshot candidate.  It never
        reserves a job; callers must pass the result to
        :meth:`dispatch_candidate`, which performs the current-state check.
        """
        observed_at = self._observed(now)
        with self._lock:
            if self._search_executor is None:
                self._search_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="telefuser-motivation-search",
                )
                self._owns_search_executor = True
            executor = self._search_executor

        def search() -> DispatchCandidate | None:
            pending_migrations, blocked_migrations = self._migration_filters(
                now=max(observed_at, self.scheduler.current_time)
            )
            # The task may start after an event callback has advanced policy
            # time.  Search from the scheduler's current timeline rather than
            # failing with a backwards-time error; dispatch_candidate still
            # rejects the captured epoch if the state changed meanwhile.
            search_at = max(observed_at, self.scheduler.current_time)
            if not self._fifo_mode:
                pending_migrations, blocked_migrations = self._migration_filters(now=search_at)
            try:
                if self.scheduler.policy_name == "motivation":
                    return self.find_compute_candidate(
                        now=search_at,
                        include_wait=False,
                        exclude_session_ids=pending_migrations,
                        immediate_only=True,
                    )
                return self.scheduler.find_best(
                    now=search_at,
                    wait_seconds=wait_seconds,
                    include_wait=True,
                    exclude_session_ids=pending_migrations,
                    blocked_migration_session_ids=blocked_migrations,
                )
            except ValueError as exc:
                # A concurrent event can advance the scheduler between the
                # time read above and find_best acquiring its lock. Retry at
                # the newer timeline; any semantic change is still caught by
                # the candidate epoch check at dispatch time.
                if "monotonic" not in str(exc):
                    raise
                if self.scheduler.policy_name == "motivation":
                    return self.find_compute_candidate(
                        now=self.scheduler.current_time,
                        include_wait=False,
                        exclude_session_ids=self._migration_filters(now=self.scheduler.current_time)[0],
                        immediate_only=True,
                    )
                return self.scheduler.find_best(
                    now=self.scheduler.current_time,
                    wait_seconds=wait_seconds,
                    include_wait=True,
                    exclude_session_ids=self._migration_filters(now=self.scheduler.current_time)[0],
                    blocked_migration_session_ids=self._migration_filters(now=self.scheduler.current_time)[1],
                )

        return executor.submit(search)

    def find_compute_candidate(
        self,
        *,
        now: float | None = None,
        include_wait: bool = False,
        exclude_session_ids: Iterable[str] = (),
        immediate_only: bool = False,
    ) -> DispatchCandidate | None:
        """Choose one stage-two candidate from a worker-local ready queue.

        Placement owns session-to-GPU assignment. Compute selection therefore
        compares batch/profile choices only among sessions already resident
        on one worker. Independent GPUs are separable resources: dispatching
        on one must not charge its latency to sessions that another GPU can
        serve concurrently.
        """
        if self.scheduler.policy_name != "motivation":
            return self.scheduler.find_best(
                now=now,
                include_wait=include_wait,
                exclude_session_ids=exclude_session_ids,
                allow_migrations=False,
            )
        observed_at = self._observed(now)
        if self.scheduler.config.worker_roles_enabled:
            # Role labels only change per-GPU search constraints.  Refresh them
            # at every compute search, including the bridge's batch-gate probe,
            # so a fast worker is never gated by a stale batch label.
            self.scheduler.refresh_worker_roles(now=observed_at)
        pending_migrations, _ = self._migration_filters(now=observed_at)
        excluded = tuple({str(value) for value in exclude_session_ids}.union(pending_migrations))
        gpus = (
            self._immediate_gpu_states(now=observed_at)
            if immediate_only
            else tuple(gpu for gpu in self.scheduler.gpus() if gpu.available)
        )
        candidates = tuple(
            candidate
            for gpu in sorted(gpus, key=lambda state: state.gpu_id)
            if (
                candidate := self.scheduler.find_best_local(
                    gpu.gpu_id,
                    now=observed_at,
                    include_wait=include_wait,
                    exclude_session_ids=excluded,
                )
            )
            is not None
        )
        if not candidates:
            return None
        # The drain loop fills the other independent GPUs in this scheduling
        # turn. Earliest completion only defines deterministic dispatch order.
        return min(
            candidates,
            key=lambda candidate: (
                candidate.start_at,
                candidate.finish_at,
                candidate.gpu_id or "",
            ),
        )

    def schedule_once(
        self,
        *,
        now: float | None = None,
        wait_seconds: float = 0.0,
        run_placement: bool = True,
    ) -> DispatchLease | None:
        """Search synchronously and dispatch one current candidate if possible.

        ``run_placement`` controls stage one. Normal action/completion events
        run only the worker-local compute stage; the periodic placement tick
        may additionally initiate one deadline-improving migration.
        """
        observed_at = self._observed(now)
        # A backend may expose readiness without installing a callback (the
        # replay/unit-test path does this).  Commit ready transfers before the
        # placement snapshot so the local stage sees the new owner without
        # adding a wait or a second global search.
        self._commit_ready_migrations(observed_at)
        if not self._fifo_mode:
            self._ensure_idle_jobs(now=observed_at)
        if run_placement and self.scheduler.policy_name == "motivation":
            self.run_placement_once(now=observed_at)
        pending_migrations, blocked_migrations = self._migration_filters(now=observed_at)
        # Stage one has already run only on a placement tick. The normal path
        # now performs stage-two worker-local batch/profile search.
        if self.scheduler.policy_name == "motivation":
            candidate = self.find_compute_candidate(
                now=observed_at,
                include_wait=False,
                # A blocked session may still run on its current owner; only
                # an already active migration must be excluded from a fresh
                # candidate snapshot.
                exclude_session_ids=pending_migrations,
                immediate_only=True,
            )
            if candidate is None:
                return None
        else:
            candidate = self.scheduler.find_best(
                now=observed_at,
                wait_seconds=wait_seconds,
                include_wait=True,
                exclude_session_ids=pending_migrations,
                blocked_migration_session_ids=blocked_migrations,
            )
        if candidate is None:
            return None
        lease = self.dispatch_candidate(candidate, now=observed_at)
        if lease is not None or candidate.wait:
            return lease
        # A migration is deliberately asynchronous. A local candidate can
        # also be deferred when its target GPU is busy: ``start_at`` is a
        # projection, never permission to enqueue work early. In either case,
        # try unrelated work only on GPUs that are free at this scheduling
        # instant; otherwise a second search could select the same future slot.
        future_local = False
        if not candidate.migration_count:
            fallback_now = self.scheduler.current_time
            future_local = not self.scheduler.candidate_ready_now(candidate, now=fallback_now)
        if not candidate.migration_count and not future_local:
            return lease
        fallback_now = self.scheduler.current_time
        if self.scheduler.policy_name == "motivation":
            fallback = self.find_compute_candidate(
                now=fallback_now,
                include_wait=False,
                exclude_session_ids=self._migration_filters(now=fallback_now)[0],
                immediate_only=True,
            )
        else:
            fallback = self.scheduler.find_best(
                now=fallback_now,
                gpu_states=self._immediate_gpu_states(now=fallback_now),
                wait_seconds=wait_seconds,
                include_wait=False,
                allow_migrations=False,
                # The first candidate may contain a session that is still useful
                # on its owner GPU. Exclude only transfers already in flight;
                # migration-disabled search rejects remote alternatives itself.
                exclude_session_ids=self._migration_filters(now=fallback_now)[0],
                blocked_migration_session_ids=self._migration_filters(now=fallback_now)[1],
            )
        if fallback is None:
            return None
        return self.dispatch_candidate(fallback, now=fallback_now)

    def _commit_ready_migrations(self, now: float) -> None:
        """Commit already-ready transfers without invoking a wakeup callback."""
        manager = self.migration_manager
        if manager is None:
            return
        for record in tuple(manager.active()):
            try:
                current = manager.poll(record.request.session_id, now=now)
                if current.state == "failed":
                    self._rollback_failed_migration(current, now=now)
                    continue
                if current.state != "ready":
                    continue
                manager.commit(record.request.session_id, now=now)
                self.scheduler.commit_migration(
                    record.request.session_id,
                    target_gpu=record.request.target_gpu,
                    now=now,
                )
                if self.migration_policy is not None:
                    self.migration_policy.record_commit(
                        record.request.session_id,
                        record.request.source_gpu,
                        record.request.target_gpu,
                        committed_at=now,
                    )
            except Exception:
                try:
                    self.scheduler.clear_migration(record.request.session_id, now=now)
                except (KeyError, ValueError):
                    pass

    def _immediate_gpu_states(self, *, now: float) -> tuple[GpuSchedulingState, ...]:
        """Return scheduler GPU snapshots that can start work at ``now``."""
        return tuple(
            gpu
            for gpu in self.scheduler.gpus()
            if (gpu.available and gpu.free_at <= now + EPSILON and gpu.reserved_memory_gb <= EPSILON)
        )

    def pending_migration_sessions(self) -> tuple[str, ...]:
        """Return sessions whose asynchronous migration is not ready to commit.

        A pending transfer is already quiescing its source worker. Keeping its
        job in every fresh global candidate causes repeated ``migration_pending``
        decisions and starves local batches, so those sessions are isolated
        until the completion callback makes the transfer ready.

        The method is a read-only policy view: it may opportunistically poll
        the transfer backend to observe completion, but it does not reserve
        jobs or mutate scheduler ownership. Callers can use it before a fresh
        search without reaching into controller internals.
        """
        if self._fifo_mode:
            return ()
        manager = self.migration_manager
        if manager is None:
            return ()
        for record in manager.active():
            try:
                manager.poll(record.request.session_id, now=self.scheduler.current_time)
            except (KeyError, RuntimeError):
                continue
        return tuple(
            record.request.session_id
            for record in manager.active()
            if record.state not in {"ready", "streaming", "completed"}
        )

    def blocked_migration_sessions(self, *, now: float | None = None) -> tuple[str, ...]:
        """Return live sessions whose remote moves are in a residence cooldown.

        A cooldown never removes a session's local work. It only tells the
        candidate enumerator not to select that session on another GPU until
        the residence window expires.
        """

        if self._fifo_mode:
            return ()
        policy = self.migration_policy
        if policy is None:
            return ()
        observed_at = self._observed(now)
        session_ids = tuple(state.session_id for state in self.scheduler.sessions() if not state.departed)
        return policy.blocked_session_ids(session_ids, now=observed_at)

    def _pending_migration_sessions(self) -> tuple[str, ...]:
        """Backward-compatible alias for :meth:`pending_migration_sessions`."""
        return self.pending_migration_sessions()

    def _migration_filters(self, *, now: float) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return migration exclusions for a policy search.

        Keeping this in one helper prevents the asynchronous and synchronous
        paths from accidentally re-enabling migration for FIFO.
        """
        if self._fifo_mode:
            return (), ()
        return (
            self.pending_migration_sessions(),
            self.blocked_migration_sessions(now=now),
        )

    def _ensure_idle_jobs(self, *, now: float) -> None:
        """Materialize at most one consumption-gated idle sentinel per session."""
        if self._fifo_mode or not self.scheduler.config.include_idle_jobs:
            return
        for state in self.scheduler.sessions():
            if state.departed:
                continue
            self.scheduler.create_idle_job(state.session_id, now=now)

    def dispatch_candidate(
        self,
        candidate: DispatchCandidate,
        *,
        now: float | None = None,
    ) -> DispatchLease | None:
        """Validate and dispatch a candidate produced by sync or async search.

        A remote candidate first starts or completes asynchronous migration.  A
        fresh search is required after ownership changes, so no stale
        candidate is reserved across the migration boundary.
        """
        observed_at = self._observed(now)
        with self._lock:
            if candidate.wait:
                self._record_dispatch(candidate, observed_at, "wait", "wait_candidate")
                return None
            # Validate before touching migration state. A remote candidate can
            # become stale while its asynchronous copy is running; committing
            # that stale ownership would race an in-flight action job.
            if not self.scheduler.validate(candidate, now=observed_at):
                self._record_dispatch(candidate, observed_at, "rejected", "stale")
                return None
            if self._fifo_mode and candidate.migration_count:
                self._record_dispatch(candidate, observed_at, "rejected", "fifo_migration_forbidden")
                return None
            # A candidate may be optimal in the projected timeline while its
            # target GPU is still running another invocation.  ``start_at``
            # is a planning fact, not permission to enqueue work early.  Only
            # migration candidates may proceed here: their asynchronous
            # transfer can overlap the current GPU invocation and is committed
            # before a fresh execution candidate is searched.
            if not candidate.migration_count and not self.scheduler.candidate_ready_now(candidate, now=observed_at):
                self._record_dispatch(candidate, observed_at, "deferred", "gpu_busy")
                return None
            if candidate.migration_count:
                if not self._prepare_migration(candidate, now=observed_at):
                    self._record_dispatch(candidate, observed_at, "deferred", "migration_pending")
                    return None
                # ``_prepare_migration`` may start/commit several independent
                # transfers in this candidate. Search again after all
                # ownership/version boundaries have been handled.
                self._record_dispatch(candidate, observed_at, "deferred", "migration_ready")
                return None
            assert candidate.gpu_id is not None
            resolver = self._dispatch_owner_resolver
            if resolver is not None:
                actual_owners = tuple(resolver(session_id) for session_id in candidate.session_ids)
                if any(owner != candidate.gpu_id for owner in actual_owners):
                    self._record_dispatch(candidate, observed_at, "rejected", "owner_mismatch")
                    return None
            jobs = tuple(
                self.scheduler.session(session_id).ready_job(include_idle=self.scheduler.config.include_idle_jobs)
                for session_id in candidate.session_ids
            )
            if any(job is None for job in jobs):
                self._record_dispatch(candidate, observed_at, "rejected", "job_missing")
                return None
            lease = DispatchLease(
                candidate=candidate,
                jobs=tuple(job for job in jobs if job is not None),
                reserved_at=observed_at,
            )
            self.scheduler.reserve(candidate, now=observed_at)
            try:
                self.dispatch(lease)
            except Exception:
                self.scheduler.rollback_reservation(candidate, now=observed_at)
                self._record_dispatch(candidate, observed_at, "error", "dispatch_exception")
                raise
            self._record_dispatch(candidate, observed_at, "dispatched", "accepted")
            return lease

    def _record_dispatch(
        self,
        candidate: DispatchCandidate,
        observed_at: float,
        outcome: str,
        reason: str,
    ) -> None:
        self.scheduler.record_dispatch_diagnostics(
            MotivationDispatchSummary(
                observed_at=observed_at,
                outcome=outcome,
                reason=reason,
                batch_size=candidate.batch_size,
                gpu_id=candidate.gpu_id,
                fidelity=candidate.fidelity,
                migration_count=candidate.migration_count,
                session_ids=candidate.session_ids,
                job_ids=candidate.job_ids,
                policy_name=candidate.policy_name,
            )
        )

    def diagnostics_snapshot(self) -> dict[str, object]:
        """Expose the injected, bounded diagnostics without owning its storage."""
        return self.scheduler.diagnostics_snapshot()

    def close(self) -> None:
        """Release search resources and abort controller-owned migrations."""
        with self._lock:
            executor = self._search_executor if self._owns_search_executor else None
            self._search_executor = None
            self._owns_search_executor = False
            self._migration_wakeup = None
        if self.migration_manager is not None:
            for record in self.migration_manager.active():
                try:
                    self.migration_manager.abort(record.request.session_id, reason="controller closed")
                except (KeyError, RuntimeError):
                    pass
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def on_completion(
        self,
        lease: DispatchLease,
        *,
        completed_at: float | None = None,
        quality: float | None = None,
    ) -> tuple[ActionJob, ...]:
        """Commit worker completion and release the profile memory reservation."""
        return self.scheduler.complete(
            lease.candidate,
            completed_at=self._observed(completed_at),
            quality=quality,
        )

    def on_compute_complete(
        self,
        lease: DispatchLease,
        *,
        completed_at: float | None = None,
    ) -> bool:
        """Release the physical GPU reservation at the child compute boundary.

        Output delivery is intentionally a later event.  Keeping that
        transport/publisher drain separate from the GPU reservation lets the
        policy start another invocation while the previous session remains
        ``in_flight`` until its exact output commits.
        """
        return self.scheduler.release_gpu_reservation(
            lease.candidate,
            completed_at=self._observed(completed_at),
        )

    def record_profile_timing(
        self,
        *,
        batch_size: int,
        fidelity: str,
        gpu_id: str,
        latency_seconds: float,
        p95_seconds: float | None = None,
    ) -> bool:
        """Feed a completed model batch into the scheduler's online timing model."""
        return self.scheduler.record_profile_timing(
            batch_size=batch_size,
            fidelity=fidelity,
            gpu_id=gpu_id,
            latency_seconds=latency_seconds,
            p95_seconds=p95_seconds,
        )

    def poll_migrations(self, *, now: float | None = None) -> tuple[SessionStateTransferRecord, ...]:
        """Poll active transfers and return records that became ready/completed."""
        if self.migration_manager is None:
            return ()
        records: list[SessionStateTransferRecord] = []
        for record in self.migration_manager.active():
            records.append(self.migration_manager.poll(record.request.session_id, now=self._observed(now)))
        return tuple(records)

    def _prepare_migration(self, candidate: DispatchCandidate, *, now: float) -> bool:
        if self._fifo_mode:
            return False
        if self.migration_manager is None or self.migration_backend_factory is None:
            # A policy caller that has no migration backend must not silently
            # execute a remote-state candidate.  It can still use local GPU
            # candidates by supplying a migration-disabled estimator/config.
            return False
        assert candidate.gpu_id is not None
        migration_started_or_committed = False
        for session_id in candidate.session_ids:
            state = self.scheduler.session(session_id)
            if state.owner_gpu == candidate.gpu_id:
                continue
            active = next(
                (record for record in self.migration_manager.active() if record.request.session_id == session_id),
                None,
            )
            if active is None:
                # The production process-NCCL backend is unlimited by
                # default: independent sessions can transfer concurrently,
                # while the backend's per-session locks and stream/event
                # fencing preserve correctness.  Keep the optional integer
                # guard for callers that explicitly configure a bound.
                max_concurrent = self.migration_manager.max_concurrent
                if max_concurrent is not None and len(self.migration_manager.active()) >= max_concurrent:
                    return False
                policy = self.migration_policy
                if policy is not None:
                    admission = policy.admit(
                        session_id,
                        state.owner_gpu,
                        candidate.gpu_id,
                        now=now,
                    )
                    if not admission.allowed:
                        return False
                request = SessionStateTransferRequest(
                    session_id=session_id,
                    source_gpu=state.owner_gpu,
                    target_gpu=candidate.gpu_id,
                    requested_at=now,
                    estimated_ready_at=max(now, candidate.start_at),
                    source_node_id=next(gpu.node_id for gpu in self.scheduler.gpus() if gpu.gpu_id == state.owner_gpu),
                    target_node_id=next(gpu.node_id for gpu in self.scheduler.gpus() if gpu.gpu_id == candidate.gpu_id),
                    source_address=next(
                        gpu.endpoint_address for gpu in self.scheduler.gpus() if gpu.gpu_id == state.owner_gpu
                    ),
                    target_address=next(
                        gpu.endpoint_address for gpu in self.scheduler.gpus() if gpu.gpu_id == candidate.gpu_id
                    ),
                )
                backend = self.migration_backend_factory(request)
                try:
                    self.migration_manager.begin(request, backend)
                except RuntimeError as exc:
                    # Keep the guard race-safe if another caller starts a
                    # migration between the capacity check and ``begin``.
                    # Duplicate-session races are also transient: the
                    # existing operation will wake a fresh policy search.
                    message = str(exc)
                    if (
                        "maximum concurrent migrations reached" in message
                        or "maximum concurrent transfers reached" in message
                        or "already has an active migration" in message
                        or "already has an active transfer" in message
                    ):
                        return False
                    raise
                self.scheduler.set_migration_ready(
                    session_id,
                    target_gpu=candidate.gpu_id,
                    ready_at=request.estimated_ready_at,
                    now=now,
                )
                add_ready_callback = getattr(backend, "add_ready_callback", None)
                if callable(add_ready_callback):
                    add_ready_callback(lambda _done: self._notify_migration_wakeup())
                add_done_callback = getattr(backend, "add_done_callback", None)
                if callable(add_done_callback):
                    add_done_callback(lambda _done: self._notify_migration_wakeup())
                migration_started_or_committed = True
                # Keep walking the candidate.  With the production unlimited
                # manager this starts every independent session transfer in
                # the same scheduling turn instead of serializing a batch
                # behind one callback at a time.
                continue
            record = self.migration_manager.poll(session_id, now=now)
            if record.state != "ready":
                return False
            try:
                self.migration_manager.commit(session_id, now=now)
                self.scheduler.commit_migration(session_id, target_gpu=candidate.gpu_id, now=now)
            except Exception:
                # A failed backend operation is no longer active in the
                # migration manager. Clear the scheduler hint as well, so the
                # next search can keep using the source GPU or retry later.
                self.scheduler.clear_migration(session_id, now=now)
                return False
            migration_started_or_committed = True
            if self.migration_policy is not None:
                self.migration_policy.record_commit(
                    session_id,
                    record.request.source_gpu,
                    record.request.target_gpu,
                    committed_at=now,
                )
        return not migration_started_or_committed

    def run_placement_once(self, *, now: float | None = None) -> bool:
        """Run one stage-one deadline-improving placement decision."""
        observed_at = self._observed(now)
        self._commit_ready_migrations(observed_at)
        pending_migrations, blocked_migrations = self._migration_filters(now=observed_at)
        if (
            self.scheduler.policy_name != "motivation"
            or self.migration_manager is None
            or self.migration_backend_factory is None
        ):
            return False
        decision = self.scheduler.plan_rehoming(
            now=observed_at,
            blocked_session_ids=tuple(set(pending_migrations).union(blocked_migrations)),
        )
        if decision is None:
            return False
        candidate = self.scheduler.placement_candidate(decision)
        self.dispatch_candidate(candidate, now=observed_at)
        return True

    def _notify_migration_wakeup(self) -> None:
        # The backend callback is the only event guaranteed to run after a
        # true asynchronous copy completes. Commit ready transfers here
        # before searching, otherwise a ready record can remain visible until
        # an unrelated user action arrives and the target GPU is never used.
        # Use the scheduler timeline rather than wall-clock time. Tests and
        # replay harnesses intentionally use a virtual/normalized timeline;
        # an async completion callback must not jump it forward unexpectedly.
        now = self.scheduler.current_time
        self._commit_ready_migrations(now)
        with self._lock:
            callback = self._migration_wakeup
        if callback is None:
            return
        try:
            callback()
        except Exception:
            # A migration completion must never poison the worker future. The
            # next control/GPU event will retry the policy search as well.
            return

    def _rollback_failed_migration(self, record: SessionStateTransferRecord, *, now: float) -> None:
        """Reconcile policy ownership after a progressive residual-copy failure."""

        session_id = record.request.session_id
        try:
            state = self.scheduler.session(session_id)
        except KeyError:
            return
        if state.owner_gpu == record.request.target_gpu:
            self.scheduler.commit_migration(
                session_id,
                target_gpu=record.request.source_gpu,
                now=now,
            )
            if self.migration_policy is not None:
                self.migration_policy.record_commit(
                    session_id,
                    record.request.target_gpu,
                    record.request.source_gpu,
                    committed_at=now,
                )
        self.scheduler.clear_migration(session_id, now=now)

    def _observed(self, now: float | None) -> float:
        observed = self._clock() if now is None else now
        if not math.isfinite(observed) or observed < 0:
            raise ValueError("observed time must be finite and non-negative")
        return observed
