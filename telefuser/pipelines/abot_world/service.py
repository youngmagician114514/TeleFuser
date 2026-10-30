"""TurboServe-style LiveKit service for ABot-World-0-5B-LF."""

from __future__ import annotations

import asyncio
import base64
import binascii
import concurrent.futures
import contextlib
import gc
import io
import math
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from telefuser.pipelines.abot_world.async_decode import _AsyncVAEDecodeQueue
from telefuser.pipelines.abot_world.continuous import (
    ABotWorldCompletedChunk,
    ABotWorldDecodedBatch,
)
from telefuser.pipelines.abot_world.fidelity import ABotWorldFidelity
from telefuser.pipelines.abot_world.interactive import (
    ABotWorldGeneratedBatch,
    ABotWorldInteractivePipeline,
    ABotWorldInteractiveSession,
    ABotWorldSessionLifecycle,
    ABotWorldSessionSnapshot,
)
from telefuser.service.livekit.model_contracts import (
    ABOT_WORLD_CAPABILITIES,
    BatchCompatibilityProvider,
    ModelServingCapabilities,
    SessionStateCodec,
)
from telefuser.service.livekit.nccl_transfer import (
    TensorTreeLayout,
    build_tensor_tree_layout,
    flatten_tensor_tree,
    flatten_tensor_tree_with_layout,
    rebuild_tensor_tree,
)
from telefuser.service.livekit.turboserve import TurboServeWorkloadDetector
from telefuser.utils.logging import logger

_CONTROL_ALIASES = {
    "ArrowUp": "W",
    "ArrowDown": "S",
    "ArrowLeft": "A",
    "ArrowRight": "D",
    "KeyW": "W",
    "KeyA": "A",
    "KeyS": "S",
    "KeyD": "D",
    "KeyI": "I",
    "KeyJ": "J",
    "KeyK": "K",
    "KeyL": "L",
    "up": "W",
    "down": "S",
    "left": "A",
    "right": "D",
    "forward": "W",
    "backward": "S",
    "w": "W",
    "a": "A",
    "s": "S",
    "d": "D",
    "i": "I",
    "j": "J",
    "k": "K",
    "l": "L",
}
_VALID_CONTROLS = frozenset("WASDIJKL")
_MAX_INPUT_IMAGE_BYTES = 10 * 1024 * 1024
_DEFAULT_OUTPUT_QUEUE_SIZE = 4
_VIDEO_OUTPUT_TYPES = frozenset({"preview", "chunk"})
_TERMINAL_OUTPUT_TYPES = frozenset({"error", "done"})
_DEFAULT_BATCH_COMPUTE_SAFETY_FACTOR = 1.10
_PACING_MAX_COALESCING_SECONDS = 0.010
_PACING_RENDEZVOUS_WAKE_GUARD_SECONDS = 0.001
_TRACE_STAGE_FIELDS = {
    "input_prepare": "input_prepare_seconds",
    "cache_collate": "cache_collate_seconds",
    "denoise": "denoise_seconds",
    "cache_scatter": "cache_scatter_seconds",
    "vae_decode": "vae_decode_seconds",
    "postprocess": "postprocess_seconds",
    "total": "total_seconds",
}
_TAEW_DECODE_MODE_NAMES = {
    0: "singleton",
    1: "synchronized_batch",
    2: "serial_fallback",
}


@dataclass
class _ABotWorldLiveKitSession:
    session_id: str
    pipeline_session: ABotWorldInteractiveSession
    output_queue: queue.Queue[dict[str, Any]]
    control_event: threading.Event
    config: dict[str, Any]
    # Idle chunks are prefetched while the user is away, but remain outside
    # the visible FIFO until a new action resumes the stream.
    held_idle_payloads: deque[dict[str, Any]] = field(default_factory=deque)
    # Keep a late idle publication ahead of the resumed action when the
    # compute-complete callback races the child output thread.
    idle_resume_pending: bool = False
    hold_idle_output: bool = False
    output_available_event: threading.Event = field(default_factory=threading.Event)
    control_idle_timeout: float = 10.0
    controls: set[str] = field(default_factory=set)
    last_control_at: float = field(default_factory=time.monotonic)
    # Monotonic time of the last change to the canonical control set. Plain
    # heartbeats with unchanged controls do not move it.
    controls_changed_at: float = 0.0
    # Urgency (same definition as ``ActionJob.resumed``): the session's first
    # action, or the first action after empty controls lasting at least the
    # service's ``resume_min_pause_seconds``. ``engaged_at`` is the input time
    # that made the next chunk urgent; ``None`` once that chunk is admitted.
    paused_since: float | None = None
    engaged_at: float | None = None
    ever_engaged: bool = False
    next_chunk_index: int = 0
    active: bool = True
    worker: threading.Thread | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    in_flight: bool = False
    ready_since: float | None = None
    # Motivation dispatches are one bounded job per selected session. The
    # bridge sets this marker so the worker emits exactly one chunk rather than
    # free-running on a held control state; idle jobs use an empty action map.
    motivation_one_shot: bool = False
    motivation_job_id: str | None = None
    motivation_kind: str | None = None
    motivation_fidelity: str | None = None
    next_playout_deadline: float = field(default_factory=time.monotonic)
    created_at: float = field(default_factory=time.monotonic)
    output_queue_high_watermark: int = 0
    dropped_video_payloads: int = 0
    dropped_status_payloads: int = 0
    scheduled_chunks: int = 0
    batch_items: int = 0
    total_queue_wait_seconds: float = 0.0
    total_compute_seconds: float = 0.0
    last_compute_seconds: float = 0.0
    last_chunk_duration_seconds: float = 0.0
    pacing_ready_at: float = field(default_factory=time.monotonic)
    # Frame credit is enabled only when a real-time publisher explicitly opts
    # in. ``output_queue`` accounts for Fq (model chunks not yet dequeued); the
    # publisher owns Fp after dequeue and reports successful capture_frame()
    # calls back here. Keeping the two quantities separate lets the scheduler
    # make EDF decisions from actual playout slack instead of a virtual chunk
    # deadline alone.
    publisher_frame_tracking_enabled: bool = False
    publisher_unsubmitted_frames: int = 0
    publisher_progress_sequence: int = -1
    publisher_progress_updated_at: float | None = None
    publisher_frames_submitted: int = 0
    publisher_frames_abandoned: int = 0
    # A continuation may be held briefly for a compatible peer. This is
    # deliberately per-session so scheduler wakeups caused by unrelated
    # controls cannot repeatedly restart the same batching timeout.
    deadline_batch_wait_until: float | None = None
    deadline_batch_wait_started_at: float | None = None
    deadline_batch_force_singleton: bool = False
    last_error: str | None = None
    migrating: bool = False
    # Frame conversion can finish after the model boundary. Keep one ordered
    # queue per session so a later batch may compute while an earlier batch is
    # copied/converted, without changing playback order.
    pending_async_outputs: deque["_AsyncChunkOutput"] = field(default_factory=deque)


@dataclass(frozen=True)
class _PolicyBatchMember:
    """Immutable Motivation metadata captured when a lease enters the queue."""

    job_id: str | None
    kind: str | None
    fidelity: str | None
    ready_at: float | None


@dataclass(frozen=True)
class _PolicyBatch:
    """One globally selected Motivation lease awaiting physical execution."""

    states: tuple[_ABotWorldLiveKitSession, ...]
    controls: tuple[dict[str, bool], ...]
    members: tuple[_PolicyBatchMember, ...]
    # A policy lease can arrive while the previous physical invocation is
    # clearing its service-local in-flight bit.  Such members are activated
    # only when this queue entry reaches the single physical lane; otherwise
    # accepting the lease would overwrite the running job's metadata.
    activate_on_pop: tuple[bool, ...] = ()


@dataclass
class _StepLaneTask:
    """One admitted chunk advancing through DiT-step boundaries."""

    state: _ABotWorldLiveKitSession
    controls: dict[str, bool]
    member: _PolicyBatchMember
    trace: dict[str, Any]
    selected_at: float
    urgent: bool
    # Intent-change time this task answers; orders urgent tasks oldest first.
    urgent_since: float = 0.0
    first_step_at: float | None = None
    last_step_completed_at: float | None = None
    model_seconds: float = 0.0
    physical_waves: int = 0
    physical_rows: int = 0
    steps: int = 0
    last_wave_size: int = 0


@dataclass(frozen=True)
class _AsyncChunkOutput:
    """One ordered frame-conversion result waiting for publication."""

    future: concurrent.futures.Future[list[list[Image.Image]]]
    batch_index: int
    frame_count: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class ABotWorldMigrationBundle:
    """Quiescent service and pipeline state transferred to another ABot worker."""

    snapshot: ABotWorldSessionSnapshot
    config: dict[str, Any]
    controls: frozenset[str]
    control_idle_timeout: float
    last_control_at: float
    next_chunk_index: int
    next_playout_deadline: float


class ABotWorldBatchCompatibilityProvider:
    """Expose ABot's existing physical-batch key through the generic contract."""

    def __init__(self, service: "ABotWorldLiveKitService") -> None:
        self._service = service

    def batch_compatibility_key(
        self,
        session_id: str,
        *,
        fidelity: str | None = None,
    ) -> tuple[object, ...]:
        state = self._service._session(session_id)
        if state is None:
            raise KeyError(session_id)
        key = self._service._batch_key_for_fidelity(
            state,
            state.motivation_fidelity if fidelity is None else fidelity,
        )
        # Fidelity is selected by the policy and is not a physical layout
        # constraint.  Preserve the historical structural key exactly.
        return tuple(key[:-1])


class ABotWorldLiveKitService:
    """One-GPU retained-session owner with coalesced causal-block scheduling.

    By default, compatible ready sessions are coalesced into one DiT invocation
    and their independent KV/RNG state is scattered back afterwards. This is
    the execution model described by TurboServe's paper and is the production
    ABot serving baseline. ``round_robin`` remains available as an ablation: it
    advances exactly one runnable session per scheduler turn.
    """

    def __init__(
        self,
        pipeline: ABotWorldInteractivePipeline,
        *,
        default_fps: int | None = None,
        model_capabilities: ModelServingCapabilities = ABOT_WORLD_CAPABILITIES,
        batch_compatibility_provider: BatchCompatibilityProvider | None = None,
        default_session_config: Mapping[str, object] | None = None,
        output_queue_size: int = _DEFAULT_OUTPUT_QUEUE_SIZE,
        output_gate_enabled: bool = True,
        control_idle_timeout: float = 10.0,
        close_timeout: float = 300.0,
        max_batch_size: int = 8,
        batching_window_ms: float = 2.0,
        max_deadline_batch_wait_ms: float = 0.0,
        batch_compute_prior_seconds: Mapping[int, float] | None = None,
        batch_compute_profile_name: str = "none",
        batch_compute_safety_factor: float = _DEFAULT_BATCH_COMPUTE_SAFETY_FACTOR,
        publisher_frame_credit_enabled: bool = False,
        publisher_frame_credit_target_seconds: float = 3.0,
        publisher_frame_credit_target_frames: int | None = None,
        publisher_frame_credit_reserve_frames: int = 4,
        publisher_frame_credit_guard_ms: float = 50.0,
        idle_suspension_seconds: float = 5.0,
        scheduler_mode: str = "batched",
        execution_granularity: str = "chunk",
        step_preempt_urgent: bool = True,
        step_max_batch_size: int | None = None,
        step_urgent_reserve: int = 1,
        resume_min_pause_seconds: float = 1.0,
    ) -> None:
        if execution_granularity not in {"chunk", "step"}:
            raise ValueError("execution_granularity must be 'chunk' or 'step'")
        if step_max_batch_size is not None and (
            isinstance(step_max_batch_size, bool) or not isinstance(step_max_batch_size, int) or step_max_batch_size < 1
        ):
            raise ValueError("step_max_batch_size must be a positive integer or None")
        if not isinstance(model_capabilities, ModelServingCapabilities):
            raise TypeError("model_capabilities must be a ModelServingCapabilities instance")
        if batch_compatibility_provider is not None and not isinstance(
            batch_compatibility_provider, BatchCompatibilityProvider
        ):
            raise TypeError("batch_compatibility_provider must implement BatchCompatibilityProvider")
        if default_fps is not None and default_fps < 1:
            raise ValueError(f"default_fps must be positive, got {default_fps}")
        if output_queue_size < 1:
            raise ValueError(f"output_queue_size must be positive, got {output_queue_size}")
        if control_idle_timeout <= 0 or close_timeout <= 0:
            raise ValueError("control_idle_timeout and close_timeout must be positive")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if publisher_frame_credit_target_frames is not None and (
            isinstance(publisher_frame_credit_target_frames, bool)
            or not isinstance(publisher_frame_credit_target_frames, int)
            or publisher_frame_credit_target_frames <= 0
        ):
            raise ValueError("publisher_frame_credit_target_frames must be a positive integer or None")
        if (
            not math.isfinite(batching_window_ms)
            or batching_window_ms < 0
            or not math.isfinite(max_deadline_batch_wait_ms)
            or max_deadline_batch_wait_ms < 0
            or not math.isfinite(publisher_frame_credit_target_seconds)
            or publisher_frame_credit_target_seconds <= 0
            or publisher_frame_credit_reserve_frames < 0
            or not math.isfinite(publisher_frame_credit_guard_ms)
            or publisher_frame_credit_guard_ms < 0
            or idle_suspension_seconds <= 0
        ):
            raise ValueError(
                "batching_window_ms, max_deadline_batch_wait_ms, and publisher_frame_credit_guard_ms must be "
                "non-negative finite values; publisher_frame_credit_target_seconds and "
                "idle_suspension_seconds must be positive; publisher_frame_credit_reserve_frames must be "
                "non-negative"
            )
        if scheduler_mode not in {"round_robin", "batched"}:
            raise ValueError("scheduler_mode must be 'round_robin' or 'batched'")
        normalized_batch_compute_priors: dict[int, float] = {}
        for raw_batch_size, raw_seconds in (batch_compute_prior_seconds or {}).items():
            if isinstance(raw_batch_size, bool) or not isinstance(raw_batch_size, int) or raw_batch_size < 1:
                raise ValueError("batch_compute_prior_seconds keys must be positive integer batch sizes")
            try:
                seconds = float(raw_seconds)
            except (TypeError, ValueError) as exc:
                raise ValueError("batch_compute_prior_seconds values must be positive finite seconds") from exc
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("batch_compute_prior_seconds values must be positive finite seconds")
            normalized_batch_compute_priors[raw_batch_size] = seconds
        if not isinstance(batch_compute_profile_name, str) or not batch_compute_profile_name.strip():
            raise ValueError("batch_compute_profile_name must be a non-empty string")
        try:
            normalized_batch_compute_safety_factor = float(batch_compute_safety_factor)
        except (TypeError, ValueError) as exc:
            raise ValueError("batch_compute_safety_factor must be a finite number greater than or equal to 1") from exc
        if not math.isfinite(normalized_batch_compute_safety_factor) or normalized_batch_compute_safety_factor < 1.0:
            raise ValueError("batch_compute_safety_factor must be a finite number greater than or equal to 1")
        self.pipeline = pipeline
        # One conversion worker is enough to overlap host frame handling with
        # the next DiT invocation. A two-item bound keeps decoded GPU tensors
        # and pinned host buffers from growing without limit when transport is
        # slower than generation.
        self._postprocess_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="abot-frame-output",
        )
        self._postprocess_slots = threading.BoundedSemaphore(2)
        self._postprocess_stopping = False
        self.model_capabilities = model_capabilities
        self.default_fps = int(model_capabilities.output_fps if default_fps is None else default_fps)
        self.batch_compatibility_provider = batch_compatibility_provider or ABotWorldBatchCompatibilityProvider(self)
        self.default_session_config = dict(default_session_config or {})
        self.output_queue_size = int(output_queue_size)
        # Production can make compute admission follow the downstream video
        # publisher. Paper/producer-capacity runs disable this gate: a model
        # completion is then the logical sink boundary and all frames in the
        # chunk count, while the bounded LiveKit queue remains best-effort
        # transport observability rather than scheduler feedback.
        self.output_gate_enabled = bool(output_gate_enabled)
        self.control_idle_timeout = float(control_idle_timeout)
        # This is independent of batching_window_seconds: the latter is also
        # an early-pacing slack, while this is a bounded timeout used to wait
        # for an otherwise absent compatible peer.
        self.max_deadline_batch_wait_seconds = float(max_deadline_batch_wait_ms) / 1000.0
        self.close_timeout = float(close_timeout)
        self.max_batch_size = int(max_batch_size)
        self.batching_window_seconds = float(batching_window_ms) / 1000.0
        # TAeW owns mutable temporal decoder state per session.  A single
        # service-local worker serializes state updates but batches rows from
        # independent sessions, allowing DiT and host conversion to proceed
        # while decode is in flight.
        taew_decode_stage = getattr(pipeline, "taew_decode_stage", None)
        self._vae_decode_queue = (
            _AsyncVAEDecodeQueue(taew_decode_stage, max_batch_size=self.max_batch_size)
            if taew_decode_stage is not None
            else None
        )
        # Offline profiles seed B>1 estimates before the first coalesced
        # dispatch. Without this, the generic fallback assumes B2 is two B1
        # calls and can make a deadline-aware rendezvous unable to bootstrap.
        # Values are raw measured wall seconds; the per-service safety factor is
        # applied only in _estimated_batch_compute_seconds.
        self.batch_compute_profile_name = batch_compute_profile_name.strip()
        self._batch_compute_priors = normalized_batch_compute_priors
        self.batch_compute_safety_factor = normalized_batch_compute_safety_factor
        # This is an opt-in experimental policy. Existing generic
        # ``pull_chunks`` consumers do not report capture progress and should
        # preserve the previous virtual-pacing behavior until a LiveKit
        # publisher explicitly enables tracking for its session.
        self.publisher_frame_credit_enabled = bool(publisher_frame_credit_enabled)
        self.publisher_frame_credit_target_seconds = float(publisher_frame_credit_target_seconds)
        self.publisher_frame_credit_target_frames = (
            None if publisher_frame_credit_target_frames is None else int(publisher_frame_credit_target_frames)
        )
        self.publisher_frame_credit_reserve_frames = int(publisher_frame_credit_reserve_frames)
        self.publisher_frame_credit_guard_seconds = float(publisher_frame_credit_guard_ms) / 1000.0
        self.idle_suspension_seconds = float(idle_suspension_seconds)
        self.scheduler_mode = scheduler_mode
        # ``step`` replaces the whole-chunk physical lane with a DiT-step lane:
        # chunks are admitted as resumable latent-step tasks and the scheduler
        # re-selects which tasks advance at every complete DiT forward.
        self.execution_granularity = execution_granularity
        self.step_preempt_urgent = bool(step_preempt_urgent)
        self.step_max_batch_size = (
            min(max_batch_size, 2) if step_max_batch_size is None else int(step_max_batch_size)
        )
        if self.step_max_batch_size > max_batch_size:
            raise ValueError("step_max_batch_size cannot exceed max_batch_size")
        if isinstance(step_urgent_reserve, bool) or not isinstance(step_urgent_reserve, int) or step_urgent_reserve < 0:
            raise ValueError("step_urgent_reserve must be a non-negative integer")
        # Extra admitted-task slots usable only by sessions whose intent just
        # changed, so a new action never waits for a running chunk to finish
        # before it can start stepping. Waves still hold at most
        # step_max_batch_size sessions; reserve tasks share them by priority.
        self.step_urgent_reserve = int(step_urgent_reserve)
        if not math.isfinite(float(resume_min_pause_seconds)) or resume_min_pause_seconds < 0:
            raise ValueError("resume_min_pause_seconds must be a non-negative finite number")
        self.resume_min_pause_seconds = float(resume_min_pause_seconds)
        self._step_urgent_admissions = 0
        self._step_runtime_lock = threading.Lock()
        self._step_runtime: Any | None = None
        self._step_tasks: dict[str, _StepLaneTask] = {}
        self._step_policy_backlog: list[tuple[_ABotWorldLiveKitSession, dict[str, bool], _PolicyBatchMember, bool]] = []
        self._step_last_controls: dict[str, frozenset[str]] = {}
        self._step_unparkable: set[str] = set()
        self._step_waves = 0
        self._step_preemptive_waves = 0
        self._step_urgent_led_waves = 0
        self._step_rows = 0
        self._sessions: dict[str, _ABotWorldLiveKitSession] = {}
        self._round_robin_order: deque[str] = deque()
        self._sessions_lock = threading.RLock()
        self._scheduler_condition = threading.Condition(self._sessions_lock)
        self._scheduler_thread: threading.Thread | None = None
        self._scheduler_stopping = False
        # Motivation dispatches enter this queue with their exact selected
        # members. The local EDF/batching selector never gets a chance to
        # split or replace an externally reserved lease.
        self._policy_batches: deque[_PolicyBatch] = deque()
        self._capacity_profile: dict[str, object] | None = None
        self._scheduler_paused = False
        self._batch_count = 0
        self._batch_item_count = 0
        self._maximum_batch_size = 0
        self._last_stage_metrics: dict[str, float | int] = {}
        self._deadline_batch_waits_started = 0
        self._deadline_batch_wait_timeouts = 0
        self._deadline_batch_filler_dispatches = 0
        self._pacing_eligible_sessions = 0
        self._pacing_throttled_sessions = 0
        self._pacing_buffered_sessions = 0
        # External Motivation leases can sit in the policy queue while a
        # publisher drains an earlier chunk. Count those boundary rejects
        # separately from output eviction so a run can distinguish genuine
        # producer/consumer mismatch from scheduler retries.
        self._policy_batch_backpressure_rejections = 0
        # Observed wall-clock runtimes make deadline rendezvous conservative.
        # Start from any selected offline profile and only move upward online.
        self._batch_compute_estimates: dict[int, float] = dict(self._batch_compute_priors)
        self._workload_detector = TurboServeWorkloadDetector()
        # The process-NCCL child installs a small callback which forwards one
        # record per actual model dispatch to the parent process.
        self._dispatch_trace_callback: Callable[[dict[str, Any]], None] | None = None
        self._dispatch_trace_sequence = 0
        # The tensor layout is stable for a retained session across chunk
        # boundaries. Reusing it avoids rebuilding the nested manifest and
        # path metadata for every migration; a shape change invalidates it.
        self._migration_tensor_layouts: dict[str, TensorTreeLayout] = {}

    @property
    def session_state_codec(self) -> SessionStateCodec | None:
        """Expose the concrete pipeline codec without coupling the service to it."""

        codec = getattr(self.pipeline, "session_state_codec", None)
        return codec if isinstance(codec, SessionStateCodec) else None

    def start(self) -> None:
        """Preload weights and start the sole GPU scheduling thread."""
        self.pipeline.preload_models()
        self._ensure_step_runtime()
        self._ensure_scheduler_started()
        logger.info("ABotWorldLiveKitService TurboServe scheduler started")

    def _ensure_step_runtime(self) -> Any | None:
        """Create the single-GPU, eager latent-step runtime used by step mode."""
        if self.execution_granularity != "step":
            return None
        with self._step_runtime_lock:
            if self._step_runtime is None:
                # Slots count whole latent rows: one F=3 chunk occupies three.
                # Single-GPU paged execution keeps one shared KV row per
                # session instead of per-sibling dense copies; measured on H100
                # it matches native per-forward cost (dense is ~33% slower).
                self._step_runtime = self.create_latent_step_runtime(
                    max_batch_size=3 * self.step_max_batch_size,
                    backend="eager",
                    local_execution=True,
                )
            return self._step_runtime

    def _close_pipeline_session(self, pipeline_session: ABotWorldInteractiveSession) -> None:
        runtime = self._step_runtime
        if runtime is not None and getattr(pipeline_session, "latent_runtime_owner", None) is runtime:
            runtime.release_session(pipeline_session.session_id, materialize=False)
        else:
            self.pipeline.close_interactive_session(pipeline_session)

    def _require_chunk_granularity(self, operation: str) -> None:
        if getattr(self, "execution_granularity", "chunk") == "step":
            raise RuntimeError(f"ABot {operation} is not supported in step execution mode")

    def create_latent_step_runtime(
        self,
        *,
        max_batch_size: int,
        backend: str = "eager",
        max_graphs: int = 4,
        refresh_ranks: Sequence[int] = (),
        local_execution: bool = False,
    ) -> Any:
        """Create a latent-step driver wired to this service's async output path.

        The driver still owns model sessions explicitly, while this service
        supplies the same bounded batch postprocess executor used by the
        normal scheduler.  A caller can pass each returned chunk to
        :meth:`publish_latent_step_output` to preserve per-session ordering.
        """
        return self.pipeline.create_continuous_runtime(
            max_batch_size=max_batch_size,
            granularity="latent_step",
            backend=backend,
            max_graphs=max_graphs,
            postprocess_submitter=self._submit_frame_postprocess,
            decode_submitter=self._submit_vae_decode,
            refresh_ranks=refresh_ranks,
            local_execution=local_execution,
        )

    def publish_latent_step_output(
        self,
        completed: ABotWorldCompletedChunk,
        payload: dict[str, Any],
    ) -> bool:
        """Publish a latent-step result through the existing ordered queue.

        Conversion is normally already submitted as one batched future by the
        runtime.  The synchronous fallback is retained for callers that use a
        runtime without a service postprocess submitter.
        """
        state = self._session(completed.session_id)
        if state is None:
            return False
        if completed.decode_future is not None:
            future = self._chain_decode_postprocess(state, completed.decode_future)
            pending = _AsyncChunkOutput(
                future=future,
                batch_index=0,
                frame_count=0,
                payload=payload,
            )
            with state.lock:
                state.pending_async_outputs.append(pending)
            future.add_done_callback(lambda _future, target=state: self._drain_async_output(target))
            return True
        future = completed.postprocess_future
        if future is None:
            converter = getattr(self.pipeline, "tensor2video_batch", None)
            frames = (
                converter(completed.decoded)[0]
                if callable(converter)
                else self.pipeline.tensor2video(completed.decoded[0])
            )
            payload["frames"] = frames
            return self._put_output(state, payload)
        pending = _AsyncChunkOutput(
            future=future,
            batch_index=completed.postprocess_batch_index,
            frame_count=completed.frames_per_session,
            payload=payload,
        )
        with state.lock:
            state.pending_async_outputs.append(pending)
        future.add_done_callback(lambda _future, target=state: self._drain_async_output(target))
        return True

    def stop(self, *, close_pipeline: bool = True) -> None:
        """Stop admission and release retained sessions.

        Offline experiment suites may keep a preloaded pipeline alive across
        independent scheduler instances by passing ``close_pipeline=False``.
        Production callers retain the original full teardown by default.
        """
        with self._scheduler_condition:
            self._scheduler_stopping = True
            # A policy batch may have been accepted by the execution boundary
            # but not yet popped by the scheduler thread. Release its local
            # in-flight marks so shutdown cannot wait for work that will never
            # execute; an external Motivation lease is rolled back by its
            # departure/dispatch-failure callback.
            while self._policy_batches:
                pending = self._policy_batches.popleft()
                for state in pending.states:
                    with state.lock:
                        state.in_flight = False
            self._scheduler_condition.notify_all()
        scheduler = self._scheduler_thread
        if scheduler is not None and scheduler.is_alive() and scheduler is not threading.current_thread():
            scheduler.join(timeout=self.close_timeout)
        with self._sessions_lock:
            session_ids = list(self._sessions)
        # Finish/cancel queued TAeW work before close_session clears the
        # mutable decoder streams it references.
        if self._vae_decode_queue is not None:
            self._vae_decode_queue.close()
        for session_id in session_ids:
            self.close_session(session_id)
        if not self._postprocess_stopping:
            self._postprocess_stopping = True
            self._postprocess_executor.shutdown(wait=True, cancel_futures=True)
        if close_pipeline:
            self.pipeline.close()

    def configure_session_capacity(self, max_sessions: int | None = None) -> dict[str, object]:
        """Estimate retained-session capacity from free memory and ABot cache geometry."""
        if max_sessions is not None and max_sessions < 1:
            raise ValueError(f"max_sessions must be positive when provided, got {max_sessions}")
        with self._sessions_lock:
            if self._sessions:
                raise RuntimeError("cannot configure retained-session capacity while sessions are active")
            if self._capacity_profile is not None:
                if self._capacity_profile["configured_limit"] != max_sessions:
                    raise RuntimeError("ABot retained-session capacity is already configured with another limit")
                return dict(self._capacity_profile)

        per_session_bytes = self._estimate_session_bytes()
        workspace_peak_bytes = 0
        profiled_session_bytes = 0
        free_bytes = 0
        pipeline_device = torch.device(getattr(self.pipeline, "device", "cpu"))
        if torch.cuda.is_available() and pipeline_device.type == "cuda":
            profile = self._profile_session_memory()
            profiled_session_bytes = int(profile["profiled_session_bytes"])
            workspace_peak_bytes = int(profile["workspace_peak_bytes"])
            per_session_bytes = max(per_session_bytes, profiled_session_bytes)
            free_bytes, _ = torch.cuda.mem_get_info(pipeline_device)
        memory_budget = max(0, int(free_bytes * 0.90))
        if free_bytes:
            computed_capacity = 0
            for candidate in range(1, 65):
                active_batch = min(candidate, self.max_batch_size) if self.scheduler_mode == "batched" else 1
                required_bytes = candidate * per_session_bytes + active_batch * workspace_peak_bytes
                if required_bytes > memory_budget:
                    break
                computed_capacity = candidate
            # A successful real-session warmup proves that one session can run even when the
            # conservative 10% allocator reserve makes the arithmetic round below one.
            computed_capacity = max(1, computed_capacity)
        else:
            computed_capacity = max_sessions or 1
        effective_capacity = min(computed_capacity, max_sessions) if max_sessions is not None else computed_capacity
        effective_batch_size = min(self.max_batch_size, effective_capacity) if self.scheduler_mode == "batched" else 1
        profile: dict[str, object] = {
            "configured_limit": max_sessions,
            "effective_capacity": effective_capacity,
            "computed_capacity": computed_capacity,
            "model": "ABot-World-0-5B-LF",
            "free_device_bytes": int(free_bytes),
            "memory_budget_bytes": memory_budget,
            "estimated_session_bytes": per_session_bytes,
            "profiled_session_bytes": profiled_session_bytes,
            "workspace_peak_bytes": workspace_peak_bytes,
            "estimated_batch_workspace_bytes": effective_batch_size * workspace_peak_bytes,
            "max_batch_size": self.max_batch_size,
            "effective_max_batch_size": effective_batch_size,
            "scheduler_mode": self.scheduler_mode,
            "execution_granularity": getattr(self, "execution_granularity", "chunk"),
            "step_max_batch_size": getattr(self, "step_max_batch_size", None),
        }
        self._capacity_profile = profile
        return dict(profile)

    def _estimate_session_bytes(self) -> int:
        dit = self.pipeline.denoise_stage.dit
        latent_height = self.pipeline.config.height // 16
        latent_width = self.pipeline.config.width // 16
        frame_tokens = (latent_height // dit.patch_size[1]) * (latent_width // dit.patch_size[2])
        head_dim = dit.dim // dit.num_heads
        element_size = torch.empty((), dtype=self.pipeline.torch_dtype).element_size()
        self_cache = 2 * dit.num_layers * dit.local_attn_size * frame_tokens * dit.num_heads * head_dim * element_size
        cross_cache = 2 * dit.num_layers * dit.text_len * dit.num_heads * head_dim * element_size
        prompt = dit.text_len * dit.text_dim * element_size if hasattr(dit, "text_dim") else 0
        # Reserve another 35% for VAE temporal state, latents, allocator fragmentation, and runtime workspaces.
        return max(1, math.ceil((self_cache + cross_cache + prompt) * 1.35))

    def _profile_session_memory(self) -> dict[str, int]:
        """Warm one real chunk and measure retained state separately from workspace peaks."""
        device = torch.device(self.pipeline.device)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        session: ABotWorldInteractiveSession | None = None
        try:
            image = self._load_image(self.default_session_config)
            prompt = str(self.default_session_config.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("ABot capacity warmup requires the default prompt")
            session = self.pipeline.create_interactive_session(
                image,
                prompt,
                seed=int(self.default_session_config.get("seed", 42)),
                session_id="__abot_capacity_warmup__",
            )
            self.pipeline.generate_next_block(
                session,
                {"W": True},
                control_latent_frames=int(self.default_session_config.get("control_latent_frames", 3)),
            )
            torch.cuda.synchronize(device)
            retained = max(1, torch.cuda.memory_allocated(device) - baseline)
            peak = max(retained, torch.cuda.max_memory_allocated(device) - baseline)
            return {
                "profiled_session_bytes": int(retained),
                "workspace_peak_bytes": int(max(0, peak - retained)),
            }
        except Exception:
            logger.exception("ABot session capacity warmup failed; using analytical memory estimate")
            return {"profiled_session_bytes": 0, "workspace_peak_bytes": 0}
        finally:
            if session is not None:
                self.pipeline.close_interactive_session(session)
            gc.collect()
            torch.cuda.empty_cache()

    def session_capacity_profile(self) -> dict[str, object] | None:
        return dict(self._capacity_profile) if self._capacity_profile is not None else None

    def has_session(self, session_id: str) -> bool:
        with self._sessions_lock:
            return session_id in self._sessions

    def create_session(self, config: dict) -> str:
        """Create a preview-only retained session; controls make it scheduler-ready."""
        self._ensure_scheduler_started()
        with self._sessions_lock:
            capacity = int(self._capacity_profile["effective_capacity"]) if self._capacity_profile else 1
            if len(self._sessions) >= capacity:
                raise RuntimeError(f"ABot retained-session capacity is exhausted (capacity={capacity})")

        session_id = str(config.get("session_id") or uuid.uuid4())
        image = self._load_image(config)
        prompt = str(config.get("prompt", self.default_session_config.get("prompt", ""))).strip()
        if not prompt:
            raise ValueError("ABot-World requires a non-empty prompt")
        fps = int(config.get("fps", self.default_session_config.get("fps", self.default_fps)))
        if fps < 1:
            raise ValueError(f"fps must be positive, got {fps}")
        session_idle_timeout = float(config.get("control_idle_timeout", self.control_idle_timeout))
        if session_idle_timeout <= 0:
            raise ValueError(f"control_idle_timeout must be positive, got {session_idle_timeout}")
        control_latent_frames = int(
            config.get("control_latent_frames", self.default_session_config.get("control_latent_frames", 3))
        )
        if control_latent_frames not in {1, 2, 3}:
            raise ValueError("control_latent_frames must be 1, 2, or 3")
        delivery_mode = str(config.get("delivery_mode", self.default_session_config.get("delivery_mode", "latest")))
        if delivery_mode not in {"latest", "lossless"}:
            raise ValueError("delivery_mode must be 'latest' or 'lossless'")
        seed = int(config.get("seed", self.default_session_config.get("seed", 42)))
        step_runtime = self._ensure_step_runtime()
        if step_runtime is not None:
            if control_latent_frames != 3:
                raise ValueError("ABot step execution currently requires control_latent_frames=3")
            pipeline_session = step_runtime.create_session(image, prompt, seed=seed, session_id=session_id)
        else:
            pipeline_session = self.pipeline.create_interactive_session(image, prompt, seed=seed, session_id=session_id)
        state = _ABotWorldLiveKitSession(
            session_id=session_id,
            pipeline_session=pipeline_session,
            output_queue=queue.Queue(maxsize=self.output_queue_size),
            control_event=threading.Event(),
            config={
                "fps": fps,
                "control_latent_frames": control_latent_frames,
                "delivery_mode": delivery_mode,
            },
            control_idle_timeout=session_idle_timeout,
        )
        with self._scheduler_condition:
            if session_id in self._sessions:
                self._close_pipeline_session(pipeline_session)
                raise ValueError(f"ABot session {session_id!r} already exists")
            capacity = int(self._capacity_profile["effective_capacity"]) if self._capacity_profile else 1
            if len(self._sessions) >= capacity:
                self._close_pipeline_session(pipeline_session)
                raise RuntimeError(f"ABot retained-session capacity is exhausted (capacity={capacity})")
            self._sessions[session_id] = state
            self._round_robin_order.append(session_id)
        self._workload_detector.record_arrival(session_id)

        preview = image.convert("RGB").resize(
            (self.pipeline.config.width, self.pipeline.config.height),
            Image.Resampling.BICUBIC,
        )
        self._put_output(
            state,
            {"type": "preview", "index": -1, "fps": fps, "timestamp": time.time(), "frames": [preview]},
        )
        return session_id

    def push_chunk(self, session_id: str, chunk: dict) -> None:
        """Apply a control message and wake the event-driven scheduler."""
        state = self._session(session_id)
        if state is None:
            return
        message_type = str(chunk.get("type", ""))
        with self._scheduler_condition, state.lock:
            if not state.active:
                return
            was_controlled = bool(state.controls)
            previous_controls = frozenset(state.controls)
            if message_type == "stop":
                state.active = False
                state.controls.clear()
                state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.CLOSING
                self._scheduler_condition.notify_all()
                return
            if message_type == "control_state":
                raw_controls = chunk.get("controls", [])
                if not isinstance(raw_controls, list):
                    raise ValueError("control_state controls must be a list")
                state.controls = self._canonical_controls(raw_controls)
            elif message_type == "control":
                control = self._canonical_control(chunk.get("control", chunk.get("key")))
                event = str(chunk.get("event") or chunk.get("action") or "press").lower()
                if event in {"reset", "reset_pose"}:
                    state.controls.clear()
                elif event == "press":
                    state.controls.add(control)
                else:
                    state.controls.discard(control)
            elif message_type in {"reset", "prompt"}:
                state.controls.clear()
            else:
                raise ValueError(f"Unsupported ABot control message type: {message_type}")
            now = time.monotonic()
            if frozenset(state.controls) != previous_controls:
                state.controls_changed_at = now
            self._track_engagement_locked(state, now)
            motivation = chunk.get("motivation")
            state.motivation_one_shot = isinstance(motivation, dict) and bool(motivation.get("one_shot"))
            motivation_kind = str(motivation.get("kind", "")) if isinstance(motivation, dict) else ""
            state.motivation_kind = motivation_kind if state.motivation_one_shot else None
            state.motivation_job_id = (
                str(motivation.get("job_id"))
                if state.motivation_one_shot and isinstance(motivation, dict) and motivation.get("job_id")
                else None
            )
            state.motivation_fidelity = (
                str(motivation.get("fidelity"))
                if state.motivation_one_shot and isinstance(motivation, dict) and motivation.get("fidelity")
                else None
            )
            state.last_control_at = now
            idle_one_shot = state.motivation_one_shot and state.motivation_kind == "idle"
            state.ready_since = now if state.controls or idle_one_shot else None
            # A newly reactivated session should not wait behind an old playout
            # prediction. Existing active sessions keep their pacing deadline so
            # frequent control updates cannot force the scheduler to free-run.
            if (state.controls and not was_controlled) or idle_one_shot:
                state.pacing_ready_at = now
            state.control_event.set()
            if state.controls:
                self._workload_detector.record_active(session_id, now)
                if state.held_idle_payloads:
                    state.idle_resume_pending = True
                    self._promote_held_idle(state)
            else:
                self._workload_detector.record_idle(session_id, now)
            self._scheduler_condition.notify_all()

    def push_batch(self, items: Sequence[tuple[str, dict]]) -> None:
        """Queue one policy-selected batch for one physical model invocation.

        The service validates every member before mutating any state. Once
        accepted, all members are marked in-flight together and the scheduler
        thread executes exactly this tuple; it does not run ``_select_batch``
        again. This is the execution-side half of an atomic Motivation lease.
        """
        entries = [(str(session_id), dict(chunk)) for session_id, chunk in items]
        if not entries:
            raise ValueError("policy batch must contain at least one session")
        if len(entries) > self.max_batch_size:
            raise RuntimeError(f"policy batch size {len(entries)} exceeds service max_batch_size={self.max_batch_size}")
        with self._scheduler_condition:
            if self._scheduler_stopping:
                raise RuntimeError("ABot scheduler is stopping")
            session_ids = [session_id for session_id, _ in entries]
            if len(session_ids) != len(set(session_ids)):
                raise RuntimeError("policy batch contains duplicate sessions")
            now = time.monotonic()
            states: list[_ABotWorldLiveKitSession] = []
            controls: list[dict[str, bool]] = []
            members: list[_PolicyBatchMember] = []
            prospective_keys: list[tuple[object, ...]] = []
            for session_id, chunk in entries:
                state = self._sessions.get(session_id)
                if state is None:
                    raise RuntimeError(f"Unknown ABot policy session {session_id!r}")
                with state.lock:
                    if not state.active:
                        raise RuntimeError(f"ABot policy session {session_id!r} is inactive")
                    if state.migrating:
                        raise RuntimeError(f"ABot policy session {session_id!r} is migrating")
                    backpressure_reason = self._policy_batch_block_reason(state, now)
                    if backpressure_reason is not None:
                        self._policy_batch_backpressure_rejections += 1
                        raise RuntimeError(
                            f"ABot policy session {session_id!r} is output-backpressured: {backpressure_reason}"
                        )
                    if str(chunk.get("type", "")) != "control_state":
                        raise ValueError("policy batches require control_state messages")
                    raw_controls = chunk.get("controls", [])
                    if not isinstance(raw_controls, list):
                        raise ValueError("control_state controls must be a list")
                    canonical = self._canonical_controls(raw_controls)
                    motivation = chunk.get("motivation")
                    if not isinstance(motivation, Mapping) or not bool(motivation.get("one_shot")):
                        raise ValueError("policy batches require a one_shot motivation marker")
                    declared_size = motivation.get("batch_size")
                    if declared_size is not None and int(declared_size) != len(entries):
                        raise RuntimeError(f"policy batch declares batch_size={declared_size}, got {len(entries)}")
                    kind = str(motivation.get("kind", "action"))
                    if kind == "idle" and canonical:
                        raise ValueError("idle policy jobs must carry empty controls")
                    if kind != "idle" and not canonical:
                        raise ValueError("action policy jobs must carry non-empty controls")
                    fidelity = motivation.get("fidelity")
                    if not isinstance(fidelity, str) or not fidelity:
                        raise ValueError("policy batch is missing fidelity")
                    states.append(state)
                    controls.append({key: True for key in canonical})
                    members.append(
                        _PolicyBatchMember(
                            job_id=(str(motivation.get("job_id")) if motivation.get("job_id") else None),
                            kind=kind,
                            fidelity=fidelity,
                            ready_at=state.ready_since,
                        )
                    )
                    prospective_keys.append(self._batch_key_for_fidelity(state, fidelity))
            if len(set(prospective_keys)) != 1:
                raise RuntimeError(
                    "policy batch contains incompatible model sessions: "
                    + "; ".join(
                        f"{state.session_id}={key!r}" for state, key in zip(states, prospective_keys, strict=True)
                    )
                )
            # The service scheduler is the single physical invocation lane. A
            # validated policy batch may arrive while an earlier invocation is
            # running; keep it in the FIFO policy queue and let that lane
            # execute it after the earlier batch clears. Rejecting here makes
            # an otherwise valid lease look like a physical dispatch failure.
            activate_on_pop: list[bool] = []
            for state, (_, chunk), applied_controls in zip(states, entries, controls, strict=True):
                motivation = chunk["motivation"]
                with state.lock:
                    # Do not reject a valid lease merely because the child
                    # has not yet published the previous physical boundary.
                    # The scheduler lane is serialized, so defer only this
                    # member's metadata update until the queued lease runs.
                    activate_later = bool(state.in_flight)
                    activate_on_pop.append(activate_later)
                    if activate_later:
                        continue
                    self._activate_policy_state(
                        state,
                        applied_controls,
                        motivation,
                        now=now,
                    )
            self._policy_batches.append(
                _PolicyBatch(
                    tuple(states),
                    tuple(controls),
                    tuple(members),
                    tuple(activate_on_pop),
                )
            )
            self._scheduler_condition.notify_all()

    def _activate_policy_state(
        self,
        state: _ABotWorldLiveKitSession,
        applied_controls: dict[str, bool],
        motivation: Mapping[str, Any],
        *,
        now: float,
    ) -> None:
        """Install one queued lease in the service's physical lane."""

        if set(applied_controls) != state.controls:
            state.controls_changed_at = now
        state.controls = set(applied_controls)
        self._track_engagement_locked(state, now)
        state.motivation_one_shot = True
        state.motivation_kind = str(motivation.get("kind", "action"))
        state.motivation_job_id = str(motivation.get("job_id")) if motivation.get("job_id") else None
        state.motivation_fidelity = str(motivation["fidelity"])
        state.last_control_at = now
        idle_one_shot = state.motivation_kind == "idle"
        if idle_one_shot:
            state.hold_idle_output = True
        else:
            state.idle_resume_pending = True
            # Resume prefetch before the fresh action output. The existing
            # output queue remains FIFO; this only makes held idle work part
            # of that queue at the action-resume boundary.
            self._promote_held_idle(state)
        state.ready_since = now if state.controls or idle_one_shot else None
        state.pacing_ready_at = now
        state.control_event.set()
        state.in_flight = True
        if state.controls:
            self._workload_detector.record_active(state.session_id, now)
        else:
            self._workload_detector.record_idle(state.session_id, now)

    def _promote_held_idle(self, state: _ABotWorldLiveKitSession) -> None:
        """Move prefetched idle payloads into the visible output FIFO."""
        while state.held_idle_payloads:
            payload = state.held_idle_payloads.popleft()
            if not self._put_output(state, payload, _hold_idle=False):
                # Lossless queues can be full. Preserve the held payload for a
                # later action boundary instead of silently losing it.
                state.held_idle_payloads.appendleft(payload)
                break

    async def pull_chunks(self, session_id: str) -> AsyncGenerator[dict, None]:
        """Yield preview and generated frames in per-session sequence order."""
        state = self._session(session_id)
        if state is None:
            return
        while True:
            payload: dict[str, Any] | None = None
            with self._scheduler_condition, state.lock:
                try:
                    payload = state.output_queue.get_nowait()
                except queue.Empty:
                    state.output_available_event.clear()
                    active = state.active
                else:
                    if state.output_queue.empty():
                        state.output_available_event.clear()
                    if state.publisher_frame_tracking_enabled and payload.get("type") == "chunk":
                        state.publisher_unsubmitted_frames += self._payload_frame_count(payload)
                    active = True
                    self._scheduler_condition.notify_all()
            if payload is None:
                if not active:
                    return
                await asyncio.to_thread(state.output_available_event.wait, 0.25)
                continue
            yield payload

    def close_session(self, session_id: str, timeout: float | None = None) -> None:
        """Wait for a chunk boundary, then release only this session's state."""
        effective_timeout = self.close_timeout if timeout is None else timeout
        deadline = time.monotonic() + effective_timeout
        with self._scheduler_condition:
            state = self._sessions.get(session_id)
            if state is None:
                return
            with state.lock:
                state.active = False
                state.controls.clear()
                state.ready_since = None
                state.output_available_event.set()
            self._scheduler_condition.notify_all()
            while True:
                with state.lock:
                    pending_async = bool(state.pending_async_outputs)
                    in_flight = state.in_flight
                if not in_flight and not pending_async:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("ABot session did not drain at close boundary before timeout: %s", session_id)
                    return
                self._drain_async_output(state)
                self._scheduler_condition.wait(min(remaining, 0.05))
            self._sessions.pop(session_id, None)
            self._migration_tensor_layouts.pop(session_id, None)
            self._step_last_controls.pop(session_id, None)
            self._step_unparkable.discard(session_id)
            self._discard_from_round_robin(session_id)
        self._workload_detector.record_departure(session_id)
        self._close_pipeline_session(state.pipeline_session)

    def prepare_migration(
        self,
        session_id: str,
        timeout: float | None = None,
    ) -> ABotWorldMigrationBundle:
        """Quiesce one session at a chunk boundary and return a CPU snapshot."""
        state = self._quiesce_migration(session_id, timeout)
        with self._scheduler_condition:
            codec = self.session_state_codec
            snapshot = (
                codec.export_state(state.pipeline_session)
                if codec is not None
                else self.pipeline.snapshot_interactive_session(state.pipeline_session)
            )
            return ABotWorldMigrationBundle(
                snapshot=snapshot,
                config=dict(state.config),
                controls=frozenset(state.controls),
                control_idle_timeout=state.control_idle_timeout,
                last_control_at=state.last_control_at,
                next_chunk_index=state.next_chunk_index,
                next_playout_deadline=state.next_playout_deadline,
            )

    def prepare_migration_nccl_metadata(self, session_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Quiesce model state for direct NCCL transfer while publisher frames drain."""
        # NCCL SST can import the target session as soon as model-owned output
        # is quiescent. Publisher-owned frames stay on the existing transport
        # route and therefore must not extend the scheduler's blocking drain.
        # A payload still sitting in the child output queue is already backed
        # by a completed model state transition; waiting for a real-time
        # consumer to dequeue it would couple migration (and thus model
        # throughput) to LiveKit backpressure. The NCCL worker pauses the
        # output pump immediately after this boundary and may discard such a
        # stale latest-mode payload on a successful handoff.
        state = self._quiesce_migration(
            session_id,
            timeout,
            wait_for_output_queue=False,
            wait_for_publisher=False,
        )
        session = state.pipeline_session
        # This session is already at its own chunk boundary. Protect its
        # lifecycle with the per-session lock instead of waiting behind an
        # unrelated GPU-wide model invocation. Idle suspension takes the same
        # session lock and observes MIGRATING, so it cannot move these tensors
        # after we publish their references. A genuinely suspended session
        # still uses the regular restore path (and its execution lock).
        session_lock = getattr(session, "lock", None)
        session_lock_context = session_lock if session_lock is not None else contextlib.nullcontext()
        with session_lock_context:
            if (
                getattr(session, "lifecycle", None) == ABotWorldSessionLifecycle.SUSPENDED
                or getattr(session, "is_resident", True) is False
            ):
                self.pipeline.restore_interactive_session(session)
            # Keep this marker until commit_migration/abort_migration.  The
            # scheduler's idle transition also preserves it, and the pipeline
            # suspension method refuses to move a marked session to CPU.
            session.lifecycle = ABotWorldSessionLifecycle.MIGRATING
            if session.taew_decode_state is None:
                raise RuntimeError("ABot session is missing its TAeW2.2 decode state")
            # The two KV cursors are control metadata, not model payload.
            # Serialize them in the control message and recreate device
            # tensors on import, avoiding NCCL's tiny mixed-dtype P2P path.
            cursor_tensors: list[torch.Tensor] = []
            cursor_slots: list[tuple[dict[str, Any], str]] = []

            def serialize_cache(cache: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
                serialized: list[dict[str, Any]] = []
                for layer in cache:
                    copied = dict(layer)
                    for key in ("global_end_index", "local_end_index"):
                        value = copied.get(key)
                        if isinstance(value, torch.Tensor):
                            if value.numel() != 1:
                                raise ValueError(f"ABot migration cursor {key!r} must be scalar")
                            if value.device.type == "cuda":
                                # Defer one batched device-to-host copy until
                                # both caches have been traversed. Repeated
                                # scalar .item() calls otherwise introduce a
                                # synchronization point for every layer.
                                cursor_tensors.append(value.detach().reshape(1))
                                cursor_slots.append((copied, key))
                            else:
                                copied[key] = int(value.item())
                        elif value is not None:
                            copied[key] = int(value)
                    serialized.append(copied)
                return serialized

            def materialize_cursor_values() -> None:
                if not cursor_tensors:
                    return
                host_values = torch.cat(cursor_tensors, dim=0).detach().cpu().tolist()
                for (slot, key), value in zip(cursor_slots, host_values, strict=True):
                    slot[key] = int(value)

            self_cache = serialize_cache(session.self_cache)
            cross_cache = serialize_cache(session.cross_cache)
            materialize_cursor_values()
            payload = {
                "prompt_emb": session.prompt_emb,
                "first_frame_latent": session.first_frame_latent,
                "self_cache": self_cache,
                "cross_cache": cross_cache,
                "vae_feat_cache": session.vae_decode_state.feat_cache,
                "taew_decode_state": self.pipeline.taew_decode_stage.export_decode_state_for_nccl(
                    session.taew_decode_state
                ),
            }
            layouts = getattr(self, "_migration_tensor_layouts", None)
            if layouts is None:
                # A few lightweight CPU fixtures construct the service via
                # ``__new__`` to exercise migration metadata in isolation.
                # Keep that supported while production instances use the
                # persistent per-session layout cache.
                layouts = {}
                self._migration_tensor_layouts = layouts
            layout = layouts.get(session_id)
            if layout is None:
                layout, skeleton, manifest, leaves = build_tensor_tree_layout(payload)
                layouts[session_id] = layout
            else:
                try:
                    skeleton, manifest, leaves = flatten_tensor_tree_with_layout(payload, layout)
                except ValueError:
                    # A fidelity/layout change can add or resize state leaves.
                    # Rebuild once and keep the next migration on the fast
                    # cached-layout path.
                    layout, skeleton, manifest, leaves = build_tensor_tree_layout(payload)
                    layouts[session_id] = layout
        # Minimal CPU pipeline doubles are also used by the snapshot unit
        # tests.  The child NCCL command path performs the unconditional
        # device preflight; keep this service-side check active whenever the
        # concrete pipeline advertises a CUDA execution device.
        pipeline_device = getattr(self.pipeline, "device", None)
        if pipeline_device is not None and torch.device(pipeline_device).type == "cuda":
            non_cuda_paths = [path for path, tensor in leaves.items() if tensor.device.type != "cuda"]
            if non_cuda_paths:
                preview = ", ".join(repr(path) for path in non_cuda_paths[:4])
                suffix = "..." if len(non_cuda_paths) > 4 else ""
                raise RuntimeError(
                    f"NCCL migration source tensors must reside on CUDA; found CPU leaves at {preview}{suffix}"
                )
        return {
            "session_id": session_id,
            "tensor_skeleton": skeleton,
            "tensor_manifest": manifest,
            "generator_state": session.generator.get_state().detach().cpu(),
            "vae_feat_idx": list(session.vae_decode_state.feat_idx),
            "next_latent_frame": session.next_latent_frame,
            "emitted_frames": session.emitted_frames,
            "ownership_epoch": session.ownership_epoch,
            "config": dict(state.config),
            "controls": sorted(state.controls),
            "control_idle_timeout": state.control_idle_timeout,
            "last_control_at": state.last_control_at,
            "next_chunk_index": state.next_chunk_index,
            "next_playout_deadline": state.next_playout_deadline,
            "state_bytes": sum(value.numel() * value.element_size() for value in leaves.values()),
            "_nccl_tensor_leaves": leaves,
        }

    def prepare_incremental_migration_nccl_metadata(
        self,
        session_id: str,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Capture a stable pre-copy base, then let the source resume.

        The NCCL worker uses this snapshot as the base of an incremental
        migration.  The source is only held at a completed chunk boundary
        while the device tensors are cloned; the clone is transferred while
        the source session continues to serve.  The later ``nccl_export``
        command computes a delta against this base and freezes the session
        only for that final delta boundary.

        A full snapshot is still used as the pre-copy base.  This is
        intentional: it preserves the existing model-state ABI while moving
        the full copy off the final ownership-critical path.  Backends with
        model-native dirty-page tracking can replace this method through the
        incremental codec contract.
        """

        metadata = self.prepare_migration_nccl_metadata(session_id, timeout)
        state = self._session(session_id)
        if state is None:
            raise KeyError(f"Unknown ABot session {session_id!r}")
        leaves = metadata.pop("_nccl_tensor_leaves")
        session = state.pipeline_session
        session_lock = getattr(session, "lock", None)
        lock_context = session_lock if session_lock is not None else contextlib.nullcontext()
        with lock_context:
            # ``prepare_migration_nccl_metadata`` already established the
            # chunk boundary and marked the source session MIGRATING.  Clone
            # on the same CUDA stream before releasing that marker so the
            # source cannot mutate the base while the clone is being made.
            base_leaves = {path: tensor.detach().clone() for path, tensor in leaves.items()}
            device = getattr(self.pipeline, "device", None)
            if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(torch.device(device))
        self.resume_migration_precopy(session_id)
        metadata["_nccl_tensor_leaves"] = base_leaves
        metadata["incremental_base"] = True
        metadata["incremental_base_state_bytes"] = sum(
            tensor.numel() * tensor.element_size() for tensor in base_leaves.values()
        )
        return metadata

    def resume_migration_precopy(self, session_id: str) -> None:
        """Resume a source after a pre-copy base has been captured."""

        with self._scheduler_condition:
            state = self._sessions.get(session_id)
            if state is None:
                return
            state.migrating = False
            if state.pipeline_session.lifecycle == ABotWorldSessionLifecycle.MIGRATING:
                state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.READY
            state.ready_since = time.monotonic() if state.controls else None
            self._scheduler_condition.notify_all()

    def migration_tensor_manifest(self, session_id: str) -> list[dict[str, Any]]:
        """Return the stable tensor shape manifest without quiescing the session.

        The manifest contains shapes/dtypes/paths only; it never exposes
        tensor values.  It is safe to publish once at session creation and
        lets a later state-transfer manager reserve target pages while the
        source finishes its current chunk.
        """

        state = self._session(session_id)
        if state is None:
            raise KeyError(f"Unknown ABot session {session_id!r}")
        session = state.pipeline_session
        session_lock = getattr(session, "lock", None)
        lock_context = session_lock if session_lock is not None else contextlib.nullcontext()
        with lock_context:
            if session.taew_decode_state is None:
                raise RuntimeError("ABot session is missing its TAeW2.2 decode state")
            payload = {
                "prompt_emb": session.prompt_emb,
                "first_frame_latent": session.first_frame_latent,
                "self_cache": session.self_cache,
                "cross_cache": session.cross_cache,
                "vae_feat_cache": session.vae_decode_state.feat_cache,
                "taew_decode_state": self.pipeline.taew_decode_stage.export_decode_state_for_nccl(
                    session.taew_decode_state
                ),
            }
            _, manifest, _ = flatten_tensor_tree(payload)
        return [dict(entry) for entry in manifest]

    def import_migration_nccl(
        self,
        metadata: Mapping[str, Any],
        tensor_leaves: Mapping[tuple[Any, ...], torch.Tensor],
        *,
        owner_worker_id: str | None = None,
        ownership_epoch: int | None = None,
        migration_layer_readiness: Any | None = None,
    ) -> str:
        """Install target-GPU tensors received by NCCL without a CPU snapshot copy."""
        self._require_chunk_granularity("session migration")
        payload = rebuild_tensor_tree(metadata["tensor_skeleton"], dict(tensor_leaves))
        # ``prepare_migration_nccl_metadata`` carries KV cursors as ordinary
        # control values.  Normalize them back to device tensors so the
        # regular eager and CUDA-graph paths can use their existing cursor
        # accessors without a special case.  Accept tensor values as well for
        # compatibility with metadata produced by an older child.
        expected_device = torch.device(getattr(self.pipeline, "device", "cpu"))
        for cache_name in ("self_cache", "cross_cache"):
            for layer in payload.get(cache_name, ()):
                if not isinstance(layer, dict):
                    continue
                for key in ("global_end_index", "local_end_index"):
                    if key not in layer:
                        continue
                    value = layer[key]
                    if isinstance(value, torch.Tensor):
                        if value.numel() != 1:
                            raise ValueError(f"ABot migration cursor {key!r} must be scalar")
                        if value.device != expected_device:
                            layer[key] = value.to(device=expected_device)
                    else:
                        layer[key] = torch.tensor([int(value)], dtype=torch.long, device=expected_device)
        snapshot = ABotWorldSessionSnapshot(
            session_id=str(metadata["session_id"]),
            prompt_emb=payload["prompt_emb"],
            first_frame_latent=payload["first_frame_latent"],
            self_cache=tuple(payload["self_cache"]),
            cross_cache=tuple(payload["cross_cache"]),
            vae_feat_cache=tuple(payload["vae_feat_cache"]),
            vae_feat_idx=tuple(int(value) for value in metadata["vae_feat_idx"]),
            taew_decode_state=dict(payload["taew_decode_state"]),
            generator_state=metadata["generator_state"],
            next_latent_frame=int(metadata["next_latent_frame"]),
            emitted_frames=int(metadata["emitted_frames"]),
            ownership_epoch=int(metadata["ownership_epoch"]),
        )
        bundle = ABotWorldMigrationBundle(
            snapshot=snapshot,
            config=dict(metadata["config"]),
            controls=frozenset(metadata["controls"]),
            control_idle_timeout=float(metadata["control_idle_timeout"]),
            last_control_at=float(metadata["last_control_at"]),
            next_chunk_index=int(metadata["next_chunk_index"]),
            next_playout_deadline=float(metadata["next_playout_deadline"]),
        )
        self._ensure_scheduler_started()
        with self._scheduler_condition:
            capacity = int(self._capacity_profile["effective_capacity"]) if self._capacity_profile else 1
            if len(self._sessions) >= capacity:
                raise RuntimeError(f"ABot retained-session capacity is exhausted (capacity={capacity})")
            if snapshot.session_id in self._sessions:
                raise ValueError(f"ABot session {snapshot.session_id!r} already exists")
        codec = self.session_state_codec
        import_device_state = getattr(codec, "import_device_state", None) if codec is not None else None
        if callable(import_device_state):
            pipeline_session = import_device_state(
                bundle.snapshot,
                owner_worker_id=owner_worker_id,
                ownership_epoch=ownership_epoch,
                migration_layer_readiness=migration_layer_readiness,
            )
        else:
            pipeline_session = self.pipeline.restore_interactive_device_snapshot(
                bundle.snapshot,
                owner_worker_id=owner_worker_id,
                ownership_epoch=ownership_epoch,
                migration_layer_readiness=migration_layer_readiness,
            )
        state = _ABotWorldLiveKitSession(
            session_id=snapshot.session_id,
            pipeline_session=pipeline_session,
            output_queue=queue.Queue(maxsize=self.output_queue_size),
            control_event=threading.Event(),
            config=dict(bundle.config),
            control_idle_timeout=bundle.control_idle_timeout,
            controls=set(bundle.controls),
            last_control_at=bundle.last_control_at,
            next_chunk_index=bundle.next_chunk_index,
            next_playout_deadline=bundle.next_playout_deadline,
            ready_since=time.monotonic() if bundle.controls else None,
        )
        with self._scheduler_condition:
            if snapshot.session_id in self._sessions:
                self.pipeline.close_interactive_session(pipeline_session)
                raise ValueError(f"ABot session {snapshot.session_id!r} already exists")
            self._sessions[state.session_id] = state
            self._round_robin_order.append(state.session_id)
            self._scheduler_condition.notify_all()
        return state.session_id

    def _quiesce_migration(
        self,
        session_id: str,
        timeout: float | None,
        *,
        wait_for_output_queue: bool = True,
        wait_for_publisher: bool = True,
    ) -> _ABotWorldLiveKitSession:
        self._require_chunk_granularity("session migration")
        effective_timeout = self.close_timeout if timeout is None else timeout
        deadline = time.monotonic() + effective_timeout
        with self._scheduler_condition:
            state = self._sessions.get(session_id)
            if state is None:
                raise KeyError(f"Unknown ABot session {session_id!r}")
            state.migrating = True
            # Latest-mode payloads are replaceable transport artifacts.  A
            # lossless session, however, must retain every queued payload even
            # when the caller requested the NCCL fast path.
            effective_wait_for_output_queue = bool(
                wait_for_output_queue or state.config.get("delivery_mode", "latest") == "lossless"
            )
            self._scheduler_condition.notify_all()
            while (
                state.in_flight
                or (effective_wait_for_output_queue and not state.output_queue.empty())
                or (
                    wait_for_publisher
                    and state.publisher_frame_tracking_enabled
                    and state.publisher_unsubmitted_frames > 0
                )
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    state.migrating = False
                    raise TimeoutError("Timed out waiting for ABot migration chunk boundary and output drain")
                self._scheduler_condition.wait(remaining)
            return state

    def discard_pending_migration_outputs(self, session_id: str) -> int:
        """Drop queued child payloads after a successful latest-mode handoff.

        Model state is advanced before a payload is put on ``output_queue``.
        During NCCL migration the source route remains authoritative until the
        target is committed, so any payload that has not yet left this
        child-local queue is a stale transport artifact rather than model
        state.  Dropping it prevents a slow LiveKit consumer from blocking
        the migration transaction.  Lossless sessions are left untouched and
        report zero; callers may choose to retain the old strict barrier for
        those sessions.
        """
        state = self._session(session_id)
        if state is None:
            return 0
        with self._scheduler_condition, state.lock:
            if state.config.get("delivery_mode", "latest") == "lossless":
                return 0
            dropped = 0
            while True:
                try:
                    payload = state.output_queue.get_nowait()
                except queue.Empty:
                    break
                if self._payload_frame_count(payload) > 0:
                    state.dropped_video_payloads += 1
                else:
                    state.dropped_status_payloads += 1
                dropped += 1
            state.output_available_event.clear()
            self._scheduler_condition.notify_all()
            return dropped

    def import_migration(
        self,
        bundle: ABotWorldMigrationBundle,
        *,
        owner_worker_id: str | None = None,
        ownership_epoch: int | None = None,
    ) -> str:
        """Install a prepared migration bundle without emitting another preview."""
        self._require_chunk_granularity("session migration")
        self._ensure_scheduler_started()
        with self._scheduler_condition:
            capacity = int(self._capacity_profile["effective_capacity"]) if self._capacity_profile else 1
            if len(self._sessions) >= capacity:
                raise RuntimeError(f"ABot retained-session capacity is exhausted (capacity={capacity})")
            if bundle.snapshot.session_id in self._sessions:
                raise ValueError(f"ABot session {bundle.snapshot.session_id!r} already exists")
        codec = self.session_state_codec
        pipeline_session = (
            codec.import_state(
                bundle.snapshot,
                owner_worker_id=owner_worker_id,
                ownership_epoch=ownership_epoch,
            )
            if codec is not None
            else self.pipeline.restore_interactive_snapshot(
                bundle.snapshot,
                owner_worker_id=owner_worker_id,
                ownership_epoch=ownership_epoch,
            )
        )
        state = _ABotWorldLiveKitSession(
            session_id=bundle.snapshot.session_id,
            pipeline_session=pipeline_session,
            output_queue=queue.Queue(maxsize=self.output_queue_size),
            control_event=threading.Event(),
            config=dict(bundle.config),
            control_idle_timeout=bundle.control_idle_timeout,
            controls=set(bundle.controls),
            last_control_at=bundle.last_control_at,
            next_chunk_index=bundle.next_chunk_index,
            next_playout_deadline=bundle.next_playout_deadline,
            ready_since=time.monotonic() if bundle.controls else None,
        )
        with self._scheduler_condition:
            if bundle.snapshot.session_id in self._sessions:
                self.pipeline.close_interactive_session(pipeline_session)
                raise ValueError(f"ABot session {bundle.snapshot.session_id!r} already exists")
            self._sessions[state.session_id] = state
            self._round_robin_order.append(state.session_id)
            self._scheduler_condition.notify_all()
        return state.session_id

    def commit_migration(self, session_id: str) -> None:
        """Release a source session after target installation and ownership commit."""
        with self._scheduler_condition:
            state = self._sessions.get(session_id)
            if state is None:
                return
            if not state.migrating or state.in_flight:
                raise RuntimeError("ABot source session is not quiescent for migration commit")
            self._sessions.pop(session_id)
            self._migration_tensor_layouts.pop(session_id, None)
            # Wake an existing pull_chunks() generator. The router will then
            # observe its source iterator close and continue on the target.
            state.active = False
            state.controls.clear()
            state.output_available_event.set()
            self._discard_from_round_robin(session_id)
            self._scheduler_condition.notify_all()
        self.pipeline.close_interactive_session(state.pipeline_session)

    def abort_migration(self, session_id: str) -> None:
        """Resume source scheduling when target installation or ownership commit fails."""
        with self._scheduler_condition:
            state = self._sessions.get(session_id)
            if state is None:
                return
            state.migrating = False
            if state.pipeline_session.lifecycle == ABotWorldSessionLifecycle.MIGRATING:
                state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.READY
            state.ready_since = time.monotonic() if state.controls else None
            self._scheduler_condition.notify_all()

    def pause_scheduler(self, timeout: float | None = None) -> None:
        """Stop selecting new batches and wait for current work to reach a boundary."""
        deadline = time.monotonic() + (self.close_timeout if timeout is None else timeout)
        with self._scheduler_condition:
            self._scheduler_paused = True
            self._scheduler_condition.notify_all()
            while any(state.in_flight for state in self._sessions.values()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._scheduler_paused = False
                    self._scheduler_condition.notify_all()
                    raise TimeoutError("Timed out pausing ABot scheduler at a chunk boundary")
                self._scheduler_condition.wait(remaining)

    def resume_scheduler(self) -> None:
        """Resume admission of ready ABot session batches after a control transaction."""
        with self._scheduler_condition:
            self._scheduler_paused = False
            self._scheduler_condition.notify_all()

    def runtime_metrics(self, session_id: str | None = None) -> dict[str, float | int | str]:
        """Return raw scheduler facts for service metadata and benchmarks."""
        with self._sessions_lock:
            if session_id is None:
                workload = self._workload_detector.snapshot()
                return {
                    "scheduler_mode": self.scheduler_mode,
                    "sessions": len(self._sessions),
                    "batches": self._batch_count,
                    "batch_items": self._batch_item_count,
                    "maximum_batch_size": self._maximum_batch_size,
                    "batch_compute_profile_name": self.batch_compute_profile_name,
                    "batch_compute_prior_2_seconds": round(self._batch_compute_priors.get(2, 0.0), 6),
                    "batch_compute_prior_3_seconds": round(self._batch_compute_priors.get(3, 0.0), 6),
                    "batch_compute_prior_4_seconds": round(self._batch_compute_priors.get(4, 0.0), 6),
                    "batch_compute_safety_factor": round(self.batch_compute_safety_factor, 6),
                    "max_deadline_batch_wait_seconds": round(self.max_deadline_batch_wait_seconds, 6),
                    "deadline_batch_waits_started": self._deadline_batch_waits_started,
                    "deadline_batch_wait_timeouts": self._deadline_batch_wait_timeouts,
                    "deadline_batch_filler_dispatches": self._deadline_batch_filler_dispatches,
                    "policy_batch_backpressure_rejections": self._policy_batch_backpressure_rejections,
                    "output_gate_enabled": int(self.output_gate_enabled),
                    "publisher_frame_credit_enabled": int(self.publisher_frame_credit_enabled),
                    "publisher_frame_credit_target_seconds": round(self.publisher_frame_credit_target_seconds, 6),
                    "publisher_frame_credit_target_frames": (
                        self.publisher_frame_credit_target_frames
                        if self.publisher_frame_credit_target_frames is not None
                        else 0
                    ),
                    "publisher_frame_credit_reserve_frames": self.publisher_frame_credit_reserve_frames,
                    "publisher_frame_credit_guard_seconds": round(self.publisher_frame_credit_guard_seconds, 6),
                    "pacing_eligible_sessions": self._pacing_eligible_sessions,
                    "pacing_throttled_sessions": self._pacing_throttled_sessions,
                    "pacing_buffered_sessions": self._pacing_buffered_sessions,
                    "active_sessions": workload.active_sessions,
                    "arrivals_per_second": round(workload.arrivals_per_second, 6),
                    "activation_volatility": round(workload.activation_volatility, 6),
                    "mean_chunk_seconds": round(workload.mean_chunk_seconds, 6),
                    "p95_chunk_seconds": round(workload.p95_chunk_seconds, 6),
                    **self._last_stage_metrics,
                }
            state = self._sessions[session_id]
            with state.lock:
                now = time.monotonic()
                # Keep the policy-side compatibility contract structural and
                # fidelity-independent. The worker reports the same shape,
                # first/continuation, KV-layout and lifecycle constraints that
                # its native batch path enforces.
                batch_key = self._batch_key(state)
                # Fidelity is a policy choice, not a physical layout key.
                # Residency/lifecycle is likewise not part of the model batch
                # contract: ``_execute_batch`` restores suspended sessions
                # before generation.  Keep only the shape/phase/KV-layout
                # fields that the native collate path actually requires.
                structural_key = batch_key[:-1]
                queued_video_frames = self._queued_video_frames(state)
                held_idle_frames = sum(self._payload_frame_count(payload) for payload in state.held_idle_payloads)
                frame_credit_frames = queued_video_frames + state.publisher_unsubmitted_frames
                return {
                    "scheduler_mode": self.scheduler_mode,
                    "scheduled_chunks": state.scheduled_chunks,
                    "batch_items": state.batch_items,
                    "output_queue_high_watermark": state.output_queue_high_watermark,
                    "dropped_video_payloads": state.dropped_video_payloads,
                    "dropped_status_payloads": state.dropped_status_payloads,
                    "active": int(bool(state.controls) and state.active),
                    "in_flight": int(state.in_flight),
                    "resident": int(state.pipeline_session.is_resident),
                    "emitted_frames": int(getattr(state.pipeline_session, "emitted_frames", 0)),
                    "total_queue_wait_seconds": round(state.total_queue_wait_seconds, 6),
                    "total_compute_seconds": round(state.total_compute_seconds, 6),
                    "pacing_ready_in_seconds": round(max(0.0, state.pacing_ready_at - time.monotonic()), 6),
                    "deadline_batch_wait_remaining_seconds": round(
                        max(0.0, (state.deadline_batch_wait_until or 0.0) - time.monotonic()), 6
                    ),
                    "pacing_buffered_video_payloads": self._queued_video_payloads(state),
                    "held_idle_video_payloads": len(state.held_idle_payloads),
                    "held_idle_video_frames": held_idle_frames,
                    "idle_resume_pending": int(state.idle_resume_pending),
                    "hold_idle_output": int(state.hold_idle_output),
                    "publisher_frame_tracking_enabled": int(state.publisher_frame_tracking_enabled),
                    "queued_video_frames": queued_video_frames,
                    "frame_credit_target_frames": self._frame_credit_target_frames(state),
                    "publisher_unsubmitted_frames": state.publisher_unsubmitted_frames,
                    "frame_credit_frames": frame_credit_frames,
                    "frame_credit_seconds": round(frame_credit_frames / max(1, int(state.config["fps"])), 6),
                    "frame_credit_deadline_in_seconds": round(self._session_deadline(state, now) - now, 6),
                    "publisher_progress_sequence": state.publisher_progress_sequence,
                    "publisher_frames_submitted": state.publisher_frames_submitted,
                    "publisher_frames_abandoned": state.publisher_frames_abandoned,
                    "batch_compatibility_key": repr(structural_key),
                }

    def set_dispatch_trace_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        """Install an optional sink for one record per model batch dispatch."""
        self._dispatch_trace_callback = callback

    @staticmethod
    def _trace_number(value: object) -> int | float | None:
        """Convert a scalar metric or scalar tensor into JSON-safe telemetry."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            value = value.item()
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            return float(value) if math.isfinite(value) else None
        return None

    def _new_dispatch_session_trace(
        self,
        state: _ABotWorldLiveKitSession,
        controls: Mapping[str, bool],
        *,
        selected_at: float,
        member: _PolicyBatchMember | None = None,
    ) -> dict[str, Any]:
        """Capture one session's position before a model invocation mutates it."""
        with state.lock:
            session = state.pipeline_session
            if member is None:
                ready_at = state.ready_since
                motivation_kind = state.motivation_kind
                motivation_job_id = state.motivation_job_id
            else:
                ready_at = member.ready_at
                motivation_kind = member.kind
                motivation_job_id = member.job_id
            if ready_at is None:
                ready_at = selected_at
            queued_video_frames = self._queued_video_frames(state)
            frame_credit_frames = queued_video_frames + state.publisher_unsubmitted_frames
            frame_credit_deadline = self._session_deadline(state, selected_at)
            return {
                "session_id": str(state.session_id),
                "chunk_index": int(state.next_chunk_index),
                # Retain the policy-selected fidelity in the audit trace so
                # post-run quality metrics can be aligned with generated
                # frames without changing the model or scheduler path.
                "fidelity": (
                    str(member.fidelity)
                    if member is not None and member.fidelity is not None
                    else (str(state.motivation_fidelity) if state.motivation_fidelity is not None else None)
                ),
                "next_latent_frame_before": self._trace_number(getattr(session, "next_latent_frame", None)),
                "next_latent_frame_after": None,
                "emitted_frames_before": self._trace_number(getattr(session, "emitted_frames", None)),
                "emitted_frames_after": None,
                "frames": None,
                "fps": int(state.config["fps"]),
                "controls": sorted(str(key) for key, enabled in controls.items() if enabled),
                "motivation_kind": motivation_kind,
                "motivation_job_id": motivation_job_id,
                "queue_wait_seconds": max(0.0, selected_at - ready_at),
                "frame_credit_enabled": int(self._uses_publisher_frame_credit(state)),
                "output_gate_enabled": int(self.output_gate_enabled),
                "queued_video_frames": queued_video_frames,
                "frame_credit_target_frames": self._frame_credit_target_frames(state),
                "publisher_unsubmitted_frames": state.publisher_unsubmitted_frames,
                "frame_credit_frames": frame_credit_frames,
                "frame_credit_deadline_in_seconds": frame_credit_deadline - selected_at,
            }

    def _finish_dispatch_session_trace(
        self,
        trace: dict[str, Any],
        state: _ABotWorldLiveKitSession,
        frames: Sequence[Image.Image] | int,
        *,
        compatibility_key: tuple[object, ...] | None = None,
    ) -> None:
        """Fill output facts after the corresponding session's chunk commits."""
        session = state.pipeline_session
        frame_count = int(frames) if isinstance(frames, int) else len(frames)
        trace.update(
            {
                "next_latent_frame_after": self._trace_number(getattr(session, "next_latent_frame", None)),
                "emitted_frames_after": self._trace_number(getattr(session, "emitted_frames", None)),
                "frames": frame_count,
            }
        )
        # Publish the post-compute KV/layout contract with the same trace as
        # the model-completion boundary.  Waiting for the later parent output
        # event lets a newly scheduled batch observe stale cursors after the
        # compute-side lease has already been committed.
        if compatibility_key is None:
            compatibility_key = self.batch_compatibility_provider.batch_compatibility_key(
                state.session_id,
                fidelity=state.motivation_fidelity,
            )
        trace["batch_compatibility_key"] = repr(compatibility_key)

    def _emit_dispatch_trace(
        self,
        *,
        selected_at: float,
        selected_wall_time: float,
        model_started_at: float | None,
        model_started_wall_time: float | None,
        completed_at: float,
        completed_wall_time: float,
        session_traces: Sequence[dict[str, Any]],
        control_latent_frames: int | None,
        stage_metrics: Mapping[str, object],
        outcome: str,
        error: str | None = None,
        event_type: str = "model_dispatch",
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Forward an audit record without ever changing serving behavior."""
        callback = getattr(self, "_dispatch_trace_callback", None)
        if not callable(callback):
            return
        sequence = int(getattr(self, "_dispatch_trace_sequence", 0)) + 1
        self._dispatch_trace_sequence = sequence
        mode_value = self._trace_number(stage_metrics.get("taew_decode_mode"))
        mode = int(mode_value) if mode_value is not None else None
        record = {
            "schema_version": 1,
            "event_type": event_type,
            "motivation_boundary": event_type == "model_dispatch",
            "trace_sequence": sequence,
            "scheduler_mode": self.scheduler_mode,
            "selected_monotonic_seconds": selected_at,
            "selected_unix_seconds": selected_wall_time,
            "model_started_monotonic_seconds": model_started_at,
            "model_started_unix_seconds": model_started_wall_time,
            "model_completed_monotonic_seconds": completed_at,
            "model_completed_unix_seconds": completed_wall_time,
            "model_duration_seconds": (
                max(0.0, completed_at - model_started_at) if model_started_at is not None else None
            ),
            "pre_model_overhead_seconds": (
                max(0.0, model_started_at - selected_at) if model_started_at is not None else None
            ),
            "batch_size": len(session_traces),
            "control_latent_frames": control_latent_frames,
            "sessions": [dict(trace) for trace in session_traces],
            "stages_seconds": {
                name: self._trace_number(stage_metrics.get(metric_name))
                for name, metric_name in _TRACE_STAGE_FIELDS.items()
            },
            "vae_decode": {
                "mode": mode,
                "mode_name": _TAEW_DECODE_MODE_NAMES.get(mode) if mode is not None else None,
                "items": self._trace_number(stage_metrics.get("taew_decode_items")),
                "effective_batch_size": self._trace_number(stage_metrics.get("taew_decode_batch_size")),
                "invocations": self._trace_number(stage_metrics.get("taew_decode_invocations")),
            },
            "outcome": outcome,
            "error": error,
        }
        if extra:
            record.update(dict(extra))
        try:
            callback(record)
        except Exception:
            logger.exception("ABot dispatch-trace callback failed")

    def _ensure_scheduler_started(self) -> None:
        with self._scheduler_condition:
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            if self._scheduler_stopping:
                raise RuntimeError("ABot scheduler is stopping")
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                daemon=True,
                name="abot-world-turboserve",
            )
            self._scheduler_thread.start()

    def _step_scheduler_loop(self) -> None:
        """Advance admitted chunks one complete DiT forward at a time.

        Every iteration (1) admits newly ready sessions and queued policy
        leases as resumable F=3 latent-step tasks, then (2) runs one physical
        wave.  A task whose controls differ from its session's previously
        admitted chunk is urgent.  With ``step_preempt_urgent`` urgent
        candidates are admitted first and may use ``step_urgent_reserve``
        extra slots; in each wave urgent tasks lead and ordinary tasks fill
        the remaining rows, so an ordinary task pauses at a step boundary only
        when rows are exhausted.  A session never has two tasks, so a newer
        intent of a running session waits for that chunk to finish.
        """
        runtime = self._ensure_step_runtime()
        assert runtime is not None
        try:
            while True:
                admissions: list[tuple[_ABotWorldLiveKitSession, dict[str, bool], _PolicyBatchMember, bool, float]] = []
                with self._scheduler_condition:
                    if self._scheduler_stopping:
                        return
                    if self._scheduler_paused:
                        self._scheduler_condition.wait(timeout=0.05)
                        continue
                    now = time.monotonic()
                    self._expire_idle_controls_locked(now)
                    while self._policy_batches:
                        policy_batch = self._policy_batches.popleft()
                        activation = policy_batch.activate_on_pop or (False,) * len(policy_batch.states)
                        self._step_policy_backlog.extend(
                            zip(policy_batch.states, policy_batch.controls, policy_batch.members, activation, strict=True)
                        )
                    admissions.extend(self._select_step_admissions_locked(now))
                    suspend_candidate = None
                    if not admissions and not self._step_tasks:
                        for state in self._sessions.values():
                            with state.lock:
                                can_park = (
                                    state.active
                                    # Only sessions holding retained step
                                    # state can park; a failed park is not
                                    # retried, so this loop cannot spin.
                                    and state.session_id in runtime._owners
                                    and state.session_id not in self._step_unparkable
                                    and not state.controls
                                    and not state.motivation_one_shot
                                    and not state.in_flight
                                    and not state.migrating
                                    and state.pipeline_session.is_resident
                                    and not state.pending_async_outputs
                                    and now - state.last_control_at >= self.idle_suspension_seconds
                                )
                            if can_park:
                                suspend_candidate = state
                                break
                        if suspend_candidate is None:
                            timeout = self._next_scheduler_wake_seconds(now)
                            if self._step_policy_backlog:
                                timeout = min(timeout, 0.005)
                            self._scheduler_condition.wait(timeout=timeout)
                            continue
                if suspend_candidate is not None:
                    try:
                        runtime.park_session(suspend_candidate.session_id)
                        suspend_candidate.pipeline_session.lifecycle = ABotWorldSessionLifecycle.SUSPENDED
                    except Exception:
                        self._step_unparkable.add(suspend_candidate.session_id)
                        logger.exception("Failed to park ABot step session %s", suspend_candidate.session_id)
                    continue
                for state, applied, member, urgent, urgent_since in admissions:
                    self._admit_step_task(runtime, state, applied, member, urgent=urgent, urgent_since=urgent_since)
                if self._step_tasks:
                    self._advance_step_wave(runtime)
        finally:
            self._abandon_step_tasks(runtime)

    def _track_engagement_locked(self, state: _ABotWorldLiveKitSession, now: float) -> None:
        """Mark the next chunk urgent on a first input or a resume after a pause."""
        if not state.controls:
            if state.paused_since is None:
                state.paused_since = now
            return
        paused_since, state.paused_since = state.paused_since, None
        if not state.ever_engaged:
            state.ever_engaged = True
            state.engaged_at = now
        elif paused_since is not None and now - paused_since >= self.resume_min_pause_seconds - 1e-9:
            state.engaged_at = now

    def _step_intent_urgency(self, state: _ABotWorldLiveKitSession, applied: Mapping[str, bool]) -> tuple[bool, float]:
        """Urgent = first action or first action after a pause (``ActionJob.resumed``).

        A changed intent alone is not urgent. Returns the engagement time,
        which orders urgent tasks FIFO.
        """
        engaged_at = state.engaged_at
        return engaged_at is not None, (engaged_at if engaged_at is not None else 0.0)

    def _select_step_admissions_locked(
        self, now: float
    ) -> list[tuple[_ABotWorldLiveKitSession, dict[str, bool], _PolicyBatchMember, bool, float]]:
        """Choose which waiting chunks become latent-step tasks this iteration.

        Candidates are the oldest queued policy lease of every session without
        a task, then locally ready sessions. With ``step_preempt_urgent``,
        intent changes are admitted first (oldest change first) and may use
        ``step_urgent_reserve`` extra slots; other candidates keep FIFO /
        deadline order and only use the base ``step_max_batch_size`` slots.
        """
        base_limit = max(1, int(self.step_max_batch_size))
        urgent_limit = base_limit + (self.step_urgent_reserve if self.step_preempt_urgent else 0)
        # (urgent, since, order, backlog_entry | None, state)
        candidates: list[tuple[bool, float, int, tuple | None, _ABotWorldLiveKitSession]] = []
        heads: set[str] = set()
        for entry in self._step_policy_backlog:
            state = entry[0]
            if state.session_id in self._step_tasks or state.session_id in heads:
                continue
            heads.add(state.session_id)
            urgent, since = self._step_intent_urgency(state, entry[1])
            candidates.append((urgent, since, len(candidates), entry, state))
        for state in self._ready_sessions(now):
            if state.session_id in self._step_tasks or state.session_id in heads:
                continue
            with state.lock:
                applied = {key: True for key in state.controls}
            urgent, since = self._step_intent_urgency(state, applied)
            candidates.append((urgent, since, len(candidates), None, state))
        if self.step_preempt_urgent:
            candidates.sort(key=lambda item: (not item[0], item[1] if item[0] else 0.0, item[2]))
        admissions = []
        consumed: set[int] = set()
        for urgent, since, _, entry, state in candidates:
            active = len(self._step_tasks) + len(admissions)
            if active >= (urgent_limit if urgent and self.step_preempt_urgent else base_limit):
                continue
            with state.lock:
                if entry is not None:
                    consumed.add(id(entry))
                    _, applied, member, activate_later = entry
                    if not state.active:
                        state.in_flight = False
                        continue
                    if activate_later:
                        self._activate_policy_state(
                            state,
                            applied,
                            {"job_id": member.job_id, "kind": member.kind, "fidelity": member.fidelity},
                            now=now,
                        )
                else:
                    state.in_flight = True
                    applied = {key: True for key in state.controls}
                    member = _PolicyBatchMember(
                        job_id=state.motivation_job_id,
                        kind=state.motivation_kind,
                        fidelity=state.motivation_fidelity,
                        ready_at=state.ready_since,
                    )
            if urgent and active >= base_limit:
                self._step_urgent_admissions += 1
            admissions.append((state, applied, member, urgent and self.step_preempt_urgent, since))
        if consumed:
            self._step_policy_backlog = [entry for entry in self._step_policy_backlog if id(entry) not in consumed]
        return admissions

    def _expire_idle_controls_locked(self, now: float) -> None:
        for state in self._sessions.values():
            with state.lock:
                if state.controls and now - state.last_control_at >= state.control_idle_timeout:
                    state.controls.clear()
                    state.ready_since = None
                    state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.IDLE

    def _admit_step_task(
        self,
        runtime: Any,
        state: _ABotWorldLiveKitSession,
        applied: dict[str, bool],
        member: _PolicyBatchMember,
        *,
        urgent: bool = False,
        urgent_since: float = 0.0,
    ) -> None:
        selected_at = time.monotonic()
        trace = self._new_dispatch_session_trace(state, applied, selected_at=selected_at, member=member)
        try:
            fidelity = ABotWorldFidelity.from_profile_name(member.fidelity) if member.fidelity else None
            runtime.submit(
                state.pipeline_session,
                applied,
                control_latent_frames=int(state.config["control_latent_frames"]),
                fidelity=fidelity,
            )
        except Exception as exc:
            completed_at = time.monotonic()
            self._emit_dispatch_trace(
                selected_at=selected_at,
                selected_wall_time=time.time() - (time.monotonic() - selected_at),
                model_started_at=None,
                model_started_wall_time=None,
                completed_at=completed_at,
                completed_wall_time=time.time(),
                session_traces=[trace],
                control_latent_frames=int(state.config["control_latent_frames"]),
                stage_metrics={},
                outcome="error",
                error=repr(exc),
                event_type="latent_step_admission",
                extra={"execution_granularity": "step"},
            )
            logger.exception("ABot step admission failed for session %s", state.session_id)
            self._fail_step_sessions([state], exc)
            return
        # The engagement is answered by this chunk; later chunks are ordinary.
        self._step_last_controls[state.session_id] = frozenset(applied)
        if urgent:
            with state.lock:
                state.engaged_at = None
        if state.pipeline_session.lifecycle == ABotWorldSessionLifecycle.SUSPENDED:
            state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.ACTIVE
        self._step_tasks[state.session_id] = _StepLaneTask(
            state, applied, member, trace, selected_at, urgent, urgent_since=urgent_since
        )

    def _advance_step_wave(self, runtime: Any) -> None:
        now = time.monotonic()
        if self.step_preempt_urgent:
            # Urgent tasks lead (oldest intent change first); ordinary tasks
            # then fill the remaining rows instead of idling, so priority
            # costs no batching unless rows are actually exhausted.
            def order(task: _StepLaneTask) -> tuple:
                return (
                    not task.urgent,
                    task.urgent_since if task.urgent else self._session_deadline(task.state, now),
                    task.selected_at,
                )
        else:

            def order(task: _StepLaneTask) -> tuple:
                return (self._session_deadline(task.state, now), task.selected_at)

        requests = runtime._requests
        available = sorted(
            (task for task in self._step_tasks.values() if task.state.session_id in requests), key=order
        )
        if not available:
            return
        head_key = runtime._compatible(requests[available[0].state.session_id])
        wave: list[_StepLaneTask] = []
        rows = 0
        for task in available:
            request = requests[task.state.session_id]
            task_rows = int(request.full_shape[2])
            if runtime._compatible(request) != head_key or rows + task_rows > runtime.max_batch_size:
                continue
            wave.append(task)
            rows += task_rows
        if not wave:
            return
        # A preemptive wave is one where an urgent task leads and some other
        # admitted task is paused at its step boundary.
        preemptive = bool(wave[0].urgent and len(wave) < len(available))
        started = time.monotonic()
        started_wall_time = time.time()
        for task in wave:
            if task.first_step_at is None:
                task.first_step_at = started
            task.steps += 1
            task.last_wave_size = len(wave)
        try:
            completed = runtime.step([task.state.session_id for task in wave])
        except Exception as exc:
            completed_at = time.monotonic()
            self._emit_dispatch_trace(
                selected_at=started,
                selected_wall_time=started_wall_time,
                model_started_at=started,
                model_started_wall_time=started_wall_time,
                completed_at=completed_at,
                completed_wall_time=time.time(),
                session_traces=[dict(task.trace) for task in wave],
                control_latent_frames=3,
                stage_metrics={},
                outcome="error",
                error=repr(exc),
                event_type="latent_step_dispatch",
                extra={
                    "execution_granularity": "step",
                    "physical_rows": rows,
                    "physical_batch_size": len(wave),
                    "preemptive": bool(preemptive),
                    "step_indices": [task.steps for task in wave],
                },
            )
            logger.exception("ABot step wave failed: sessions=%s", [task.state.session_id for task in wave])
            for task in wave:
                self._step_tasks.pop(task.state.session_id, None)
                runtime._requests.pop(task.state.session_id, None)
                task.state.pipeline_session.step_task_active = False
            self._fail_step_sessions([task.state for task in wave], exc)
            return
        completed_at = time.monotonic()
        wave_seconds = max(0.0, completed_at - started)
        for task in wave:
            task.last_step_completed_at = completed_at
            task.model_seconds += wave_seconds
            task.physical_waves += 1
            task.physical_rows += rows
        self._step_waves += 1
        self._step_preemptive_waves += int(preemptive)
        self._step_urgent_led_waves += int(wave[0].urgent)
        self._step_rows += rows
        self._emit_dispatch_trace(
            selected_at=started,
            selected_wall_time=started_wall_time,
            model_started_at=started,
            model_started_wall_time=started_wall_time,
            completed_at=completed_at,
            completed_wall_time=time.time(),
            session_traces=[dict(task.trace) for task in wave],
            control_latent_frames=3,
            stage_metrics={},
            outcome="ok",
            event_type="latent_step_dispatch",
            extra={
                "execution_granularity": "step",
                "physical_rows": rows,
                "physical_batch_size": len(wave),
                "preemptive": bool(preemptive),
                "step_indices": [task.steps for task in wave],
            },
        )
        for chunk in completed:
            task = self._step_tasks.pop(chunk.session_id)
            self._finish_step_task(task, chunk, completed_at)

    def _finish_step_task(self, task: _StepLaneTask, chunk: ABotWorldCompletedChunk, completed_at: float) -> None:
        state = task.state
        frame_count = int(chunk.frames_per_session) if int(chunk.frames_per_session) > 0 else 4 * int(
            state.config["control_latent_frames"]
        )
        first_step_at = task.first_step_at or task.selected_at
        completion_latency_seconds = max(0.0, completed_at - first_step_at)
        model_compute_seconds = max(0.0, task.model_seconds)
        observed_compute_seconds = completion_latency_seconds
        compatibility_key = self.batch_compatibility_provider.batch_compatibility_key(
            state.session_id, fidelity=state.motivation_fidelity
        )
        with state.lock:
            queue_wait = float(task.trace.get("queue_wait_seconds", 0.0))
            state.total_queue_wait_seconds += queue_wait
            state.total_compute_seconds += observed_compute_seconds
            state.scheduled_chunks += 1
            state.batch_items += task.last_wave_size
            payload = {
                "type": "chunk",
                "index": state.next_chunk_index,
                "fps": int(state.config["fps"]),
                "timestamp": time.time(),
                "controls": sorted(task.controls),
                "scheduler": {
                    "batch_size": task.last_wave_size,
                    "fidelity": task.member.fidelity,
                    "motivation_job_id": task.member.job_id,
                    "motivation_kind": task.trace.get("motivation_kind"),
                    "queue_wait_seconds": round(queue_wait, 6),
                    "compute_seconds": round(model_compute_seconds, 6),
                    "completion_latency_seconds": round(completion_latency_seconds, 6),
                    "admission_to_output_seconds": round(max(0.0, completed_at - task.selected_at), 6),
                    "physical_waves": task.physical_waves,
                    "physical_rows": task.physical_rows,
                    "execution_granularity": "step",
                    "dit_steps": task.steps,
                    "urgent": task.urgent,
                },
            }
            self._commit_chunk_pacing_locked(
                state,
                frame_count=frame_count,
                completed_at=completed_at,
                observed_compute_seconds=observed_compute_seconds,
            )
            self._finish_dispatch_session_trace(task.trace, state, frame_count, compatibility_key=compatibility_key)
        self._clear_executed_policy_job(state, task.member.job_id)
        with self._scheduler_condition:
            with state.lock:
                state.in_flight = False
            self._scheduler_condition.notify_all()
        self._emit_dispatch_trace(
            selected_at=task.selected_at,
            selected_wall_time=time.time() - (time.monotonic() - task.selected_at),
            model_started_at=task.first_step_at,
            model_started_wall_time=None,
            completed_at=completed_at,
            completed_wall_time=time.time(),
            session_traces=[task.trace],
            control_latent_frames=int(state.config["control_latent_frames"]),
            stage_metrics={},
            outcome="ok",
            event_type="chunk_complete",
            extra={
                "execution_granularity": "step",
                "physical_waves": task.physical_waves,
                "physical_rows": task.physical_rows,
                "model_compute_seconds": model_compute_seconds,
                "completion_latency_seconds": completion_latency_seconds,
            },
        )
        published = self.publish_latent_step_output(chunk, payload)
        if not published:
            with state.lock:
                state.last_error = "ABot completed step chunk was not accepted by output queue"
            self._emit_dispatch_trace(
                selected_at=task.selected_at,
                selected_wall_time=time.time() - (time.monotonic() - task.selected_at),
                model_started_at=task.first_step_at,
                model_started_wall_time=None,
                completed_at=completed_at,
                completed_wall_time=time.time(),
                session_traces=[task.trace],
                control_latent_frames=int(state.config["control_latent_frames"]),
                stage_metrics={},
                outcome="error",
                error=state.last_error,
                event_type="chunk_output_failure",
                extra={"execution_granularity": "step"},
            )

    def _fail_step_sessions(self, states: Sequence[_ABotWorldLiveKitSession], exc: BaseException) -> None:
        with self._scheduler_condition:
            for state in states:
                with state.lock:
                    state.last_error = str(exc)
                    state.active = False
                    state.in_flight = False
                    state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.FAILED
            self._scheduler_condition.notify_all()
        for state in states:
            self._put_output(state, {"type": "error", "error": str(exc), "timestamp": time.time()})

    def _abandon_step_tasks(self, runtime: Any) -> None:
        """Drop unfinished step tasks at shutdown so sessions can be released."""
        with self._scheduler_condition:
            for state, *_ in self._step_policy_backlog:
                with state.lock:
                    state.in_flight = False
            self._step_policy_backlog.clear()
            for session_id, task in tuple(self._step_tasks.items()):
                runtime._requests.pop(session_id, None)
                task.state.pipeline_session.step_task_active = False
                with task.state.lock:
                    task.state.in_flight = False
            self._step_tasks.clear()
            self._scheduler_condition.notify_all()

    def _scheduler_loop(self) -> None:
        if self.execution_granularity == "step":
            self._step_scheduler_loop()
            return
        while True:
            suspend_candidate: _ABotWorldLiveKitSession | None = None
            with self._scheduler_condition:
                if self._scheduler_stopping:
                    return
                now = time.monotonic()
                if self._scheduler_paused:
                    self._scheduler_condition.wait(timeout=0.05)
                    continue
                for state in self._sessions.values():
                    with state.lock:
                        if state.controls and now - state.last_control_at >= state.control_idle_timeout:
                            state.controls.clear()
                            state.ready_since = None
                            self._clear_deadline_batch_wait(state)
                            state.deadline_batch_force_singleton = False
                            if not state.migrating:
                                state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.IDLE
                        if (
                            not state.controls
                            and not state.motivation_one_shot
                            and not state.in_flight
                            and not state.migrating
                            and state.pipeline_session.is_resident
                            and now - state.last_control_at >= self.idle_suspension_seconds
                        ):
                            suspend_candidate = state
                            break
                policy_batch = self._policy_batches.popleft() if self._policy_batches else None
                if policy_batch is not None:
                    batch = list(policy_batch.states)
                    controls = list(policy_batch.controls)
                    members = list(policy_batch.members)
                    # A lease submitted during the previous physical call was
                    # validated but not installed into the service state. The
                    # scheduler loop is the only physical invocation lane, so
                    # activate those deferred members immediately before
                    # executing this queued batch.
                    activation = policy_batch.activate_on_pop
                    if activation:
                        for state, applied_controls, member, activate_later in zip(
                            batch,
                            controls,
                            members,
                            activation,
                            strict=True,
                        ):
                            if not activate_later:
                                continue
                            with state.lock:
                                if not state.active:
                                    continue
                                self._activate_policy_state(
                                    state,
                                    applied_controls,
                                    {
                                        "job_id": member.job_id,
                                        "kind": member.kind,
                                        "fidelity": member.fidelity,
                                    },
                                    now=now,
                                )
                    # A session can depart while its reserved lease is still
                    # queued. Do not execute stale controls against an inactive
                    # service state; clear the local marks and let the bridge
                    # roll back the policy reservation.
                    stale_policy_batch = False
                    for state in batch:
                        with state.lock:
                            stale_policy_batch = stale_policy_batch or not state.active
                    if stale_policy_batch:
                        for state in batch:
                            with state.lock:
                                state.in_flight = False
                        batch = []
                        controls = []
                        members = []
                else:
                    ready = self._ready_sessions(now)
                    if not ready and suspend_candidate is None:
                        self._scheduler_condition.wait(timeout=self._next_scheduler_wake_seconds(now))
                        continue
                    if self.scheduler_mode == "batched" and ready and len(ready) < self.max_batch_size:
                        wait_seconds = self._batch_formation_wait_seconds(ready, now)
                        deadline_wait_active = any(state.deadline_batch_wait_until is not None for state in ready)
                        if wait_seconds > 0:
                            self._scheduler_condition.wait(timeout=wait_seconds)
                            if deadline_wait_active:
                                # A new control or peer readiness wakes this
                                # condition. Re-evaluate from the EDF head instead
                                # of dispatching the old singleton and losing its
                                # persistent dynamic-batching hold.
                                continue
                        now = time.monotonic()
                        ready = self._ready_sessions(now)
                    batch = self._select_batch(ready, now=now)
                    controls: list[dict[str, bool]] = []
                    members: list[_PolicyBatchMember] | None = None
                    if batch:
                        for state in batch:
                            with state.lock:
                                self._clear_deadline_batch_wait(state)
                                state.deadline_batch_force_singleton = False
                                state.in_flight = True
                                controls.append({key: True for key in state.controls})

            if not batch:
                if suspend_candidate is not None:
                    try:
                        self.pipeline.suspend_interactive_session(suspend_candidate.pipeline_session)
                    except Exception:
                        logger.exception("Failed to suspend ABot session %s", suspend_candidate.session_id)
                continue
            self._execute_batch(batch, controls, members=members)

    def _ready_sessions(self, now: float) -> list[_ABotWorldLiveKitSession]:
        ready: list[_ABotWorldLiveKitSession] = []
        pacing_eligible = 0
        pacing_throttled = 0
        pacing_buffered = 0
        for state in self._sessions.values():
            with state.lock:
                lossless_blocked = (
                    self.output_gate_enabled
                    and state.config["delivery_mode"] == "lossless"
                    and state.output_queue.full()
                )
                idle_one_shot = state.motivation_one_shot and state.motivation_kind == "idle"
                if (
                    state.active
                    and (state.controls or idle_one_shot)
                    and not state.in_flight
                    and not state.migrating
                    and not lossless_blocked
                ):
                    if state.ready_since is None:
                        state.ready_since = now
                    if self.output_gate_enabled and state.config["delivery_mode"] == "latest":
                        frame_credit_enabled = self._uses_publisher_frame_credit(state)
                        buffered_video_payloads = 0 if frame_credit_enabled else self._queued_video_payloads(state)
                        pacing_ready_at = (
                            self._frame_credit_ready_at(state, now) if frame_credit_enabled else state.pacing_ready_at
                        )
                        pacing_ready = now + self._pacing_coalescing_slack_seconds(state) >= pacing_ready_at
                        if buffered_video_payloads or not pacing_ready:
                            pacing_throttled += 1
                            pacing_buffered += int(bool(buffered_video_payloads))
                            continue
                        pacing_eligible += 1
                    ready.append(state)
        self._pacing_eligible_sessions = pacing_eligible
        self._pacing_throttled_sessions = pacing_throttled
        self._pacing_buffered_sessions = pacing_buffered
        ready.sort(key=lambda state: (self._session_deadline(state, now), state.ready_since or now, state.session_id))
        return ready

    def _next_scheduler_wake_seconds(self, now: float) -> float:
        """Wake promptly for a pacing deadline while retaining event-driven idling."""
        next_wake_at: float | None = None
        for state in self._sessions.values():
            with state.lock:
                idle_one_shot = state.motivation_one_shot and state.motivation_kind == "idle"
                if state.active and state.controls:
                    control_expiry = state.last_control_at + state.control_idle_timeout
                    next_wake_at = control_expiry if next_wake_at is None else min(next_wake_at, control_expiry)
                    if (
                        self.output_gate_enabled
                        and state.config["delivery_mode"] == "latest"
                        and not state.in_flight
                        and not state.migrating
                        and (self._uses_publisher_frame_credit(state) or not self._queued_video_payloads(state))
                    ):
                        pacing_wake = (
                            self._frame_credit_ready_at(state, now)
                            if self._uses_publisher_frame_credit(state)
                            else state.pacing_ready_at - self._pacing_coalescing_slack_seconds(state)
                        )
                        next_wake_at = pacing_wake if next_wake_at is None else min(next_wake_at, pacing_wake)
                elif (
                    not state.in_flight
                    and not state.migrating
                    and state.pipeline_session.is_resident
                    and not state.controls
                    and not idle_one_shot
                ):
                    suspension_at = state.last_control_at + self.idle_suspension_seconds
                    next_wake_at = suspension_at if next_wake_at is None else min(next_wake_at, suspension_at)
        if next_wake_at is None:
            return 0.05
        return max(0.001, next_wake_at - now)

    def _pacing_coalescing_slack_seconds(self, state: _ABotWorldLiveKitSession) -> float:
        """Allow a small, bounded early window so near-aligned sessions still batch."""
        if state.last_chunk_duration_seconds <= 0:
            return self.batching_window_seconds
        return max(
            self.batching_window_seconds,
            min(_PACING_MAX_COALESCING_SECONDS, state.last_chunk_duration_seconds * 0.05),
        )

    def _clear_deadline_batch_wait(
        self,
        state: _ABotWorldLiveKitSession,
        *,
        timed_out: bool = False,
    ) -> None:
        """Clear an in-progress deadline-aware batching hold.

        The scheduler owns these transient fields. Callers hold ``state.lock``
        whenever the service is running concurrently.
        """
        if state.deadline_batch_wait_until is None:
            return
        if timed_out:
            self._deadline_batch_wait_timeouts += 1
        state.deadline_batch_wait_until = None
        state.deadline_batch_wait_started_at = None

    def _deadline_batch_wait_seconds(
        self,
        state: _ABotWorldLiveKitSession,
        now: float,
    ) -> tuple[float, bool]:
        """Return remaining peer-wait budget and whether it just expired.

        A timeout is created once for the EDF head rather than on every
        scheduler wakeup. The hypothetical second item gives a conservative
        B=2 latest-start boundary even before a peer is known.
        """
        if (
            self.max_deadline_batch_wait_seconds <= 0
            or self.max_batch_size < 2
            or state.scheduled_chunks == 0
            or state.config["delivery_mode"] != "latest"
            or (
                self.output_gate_enabled
                and not self._uses_publisher_frame_credit(state)
                and self._queued_video_payloads(state)
            )
        ):
            return 0.0, False

        if state.deadline_batch_wait_until is not None:
            remaining = state.deadline_batch_wait_until - now
            if remaining <= 0:
                self._clear_deadline_batch_wait(state, timed_out=True)
                return 0.0, True
            return remaining, False

        latest_start = self._session_deadline(state, now) - self._estimated_batch_compute_seconds((state, state))
        wait_until = min(now + self.max_deadline_batch_wait_seconds, latest_start)
        if wait_until <= now:
            return 0.0, False
        state.deadline_batch_wait_started_at = now
        state.deadline_batch_wait_until = wait_until
        self._deadline_batch_waits_started += 1
        return wait_until - now, False

    def _active_deadline_batch_waiter(
        self,
        ready: Sequence[_ABotWorldLiveKitSession],
        now: float,
    ) -> _ABotWorldLiveKitSession | None:
        """Return the held ready session with the earliest playout deadline."""
        waiting: list[_ABotWorldLiveKitSession] = []
        for state in ready:
            with state.lock:
                if (
                    state.deadline_batch_wait_until is not None
                    and state.deadline_batch_wait_until > now
                    and not state.deadline_batch_force_singleton
                ):
                    waiting.append(state)
        if not waiting:
            return None
        return min(
            waiting,
            key=lambda state: (
                self._session_deadline(state, now),
                state.deadline_batch_wait_until or float("inf"),
                state.session_id,
            ),
        )

    def _can_dispatch_before_waiter(
        self,
        batch: Sequence[_ABotWorldLiveKitSession],
        waiter: _ABotWorldLiveKitSession,
        now: float,
    ) -> bool:
        """Whether an EDF batch may run before a held singleton safely.

        This reserves enough time for the held session to fall back to B=1.
        First chunks and lossless work remain latency/consumer critical and are
        allowed through immediately; they are not part of the optional wait.
        """
        if any(state is waiter for state in batch):
            return True
        if any(state.scheduled_chunks == 0 or state.config["delivery_mode"] != "latest" for state in batch):
            return True
        batch_finish = now + self._estimated_batch_compute_seconds(batch)
        if batch_finish > min(self._session_deadline(state, now) for state in batch):
            return False
        waiter_finish = batch_finish + self._estimated_batch_compute_seconds((waiter,))
        return waiter_finish <= self._session_deadline(waiter, now)

    def _has_compatible_ready_peer(
        self,
        state: _ABotWorldLiveKitSession,
        ready: Sequence[_ABotWorldLiveKitSession],
    ) -> bool:
        pivot_key = self._batch_key(state)
        return any(candidate is not state and self._batch_key(candidate) == pivot_key for candidate in ready)

    def _batch_formation_wait_seconds(
        self,
        ready: Sequence[_ABotWorldLiveKitSession],
        now: float,
    ) -> float:
        """Wait for a compatible continuation only while all playout deadlines are safe."""
        batch = self._select_batch(ready, now=now)
        if batch and batch[0].deadline_batch_force_singleton:
            return 0.0
        held_batch_waiter: _ABotWorldLiveKitSession | None = None
        if len(batch) >= 2 and any(state.deadline_batch_wait_until is not None for state in batch):
            # A B=1 hold may grow to B=3, but never by consuming the B=2
            # fallback budget. Larger already-ready batches still launch now.
            if len(batch) != 2 or self.max_batch_size < 3:
                return 0.0
            held_batch_waiter = next(
                (state for state in batch if state.deadline_batch_wait_until is not None),
                None,
            )
            if held_batch_waiter is None:
                return 0.0

            # Preserve the original configured cap, then tighten it to the
            # latest safe B=2 start for both ready members.
            b2_latest_safe_start = self._latest_safe_batch_start(batch, now=now)
            with held_batch_waiter.lock:
                wait_until = held_batch_waiter.deadline_batch_wait_until
                if wait_until is None:
                    return 0.0
                held_batch_waiter.deadline_batch_wait_until = min(wait_until, b2_latest_safe_start)
                if held_batch_waiter.deadline_batch_wait_until <= now:
                    return 0.0
        waiter = self._active_deadline_batch_waiter(ready, now)
        if waiter is not None and all(state is not waiter for state in batch):
            if self._can_dispatch_before_waiter(batch, waiter, now):
                self._deadline_batch_filler_dispatches += 1
                return 0.0
            # The EDF candidate would consume the singleton fallback budget of
            # the held request. Dispatch the held request now rather than
            # allowing a speculative wait to become an avoidable deadline miss.
            with waiter.lock:
                waiter.deadline_batch_force_singleton = True
            return 0.0
        if not batch or len(batch) >= self.max_batch_size:
            return 0.0

        # First generated chunks stay latency-critical. They may coalesce when
        # peers are ready in the same turn, but never wait for a future peer.
        if any(state.scheduled_chunks == 0 for state in batch):
            return 0.0
        # Lossless queues are governed by consumer backpressure rather than a
        # playout deadline, so preserve their original micro-batching behavior.
        if any(state.config["delivery_mode"] != "latest" for state in batch):
            return self.batching_window_seconds
        legacy_wait = min(
            self.batching_window_seconds,
            max(0.0, self._latest_safe_batch_start(batch, now=now) - now),
        )
        if len(batch) == 1 and self._has_compatible_ready_peer(batch[0], ready):
            # A ready peer was considered but did not make a deadline-safe
            # batch. Waiting for another peer cannot improve this EDF turn.
            return 0.0
        wait_state = held_batch_waiter or batch[0]
        with wait_state.lock:
            deadline_wait, deadline_wait_expired = self._deadline_batch_wait_seconds(wait_state, now)
        if deadline_wait_expired:
            return 0.0

        pivot_key = self._batch_key(batch[0])
        selected_ids = {state.session_id for state in batch}
        rendezvous_waits: list[float] = []
        for candidate in self._sessions.values():
            if candidate.session_id in selected_ids:
                continue
            with candidate.lock:
                if (
                    not candidate.active
                    or not candidate.controls
                    or candidate.in_flight
                    or candidate.migrating
                    or candidate.config["delivery_mode"] != "latest"
                    or candidate.scheduled_chunks == 0
                    or self._batch_key(candidate) != pivot_key
                    # A generated chunk owned by the publisher has an external
                    # dequeue time, so it cannot be a rendezvous promise.
                    or not self.output_gate_enabled
                    or (not self._uses_publisher_frame_credit(candidate) and self._queued_video_payloads(candidate))
                ):
                    continue

                release_at = (
                    self._frame_credit_ready_at(candidate, now)
                    if self._uses_publisher_frame_credit(candidate)
                    else candidate.pacing_ready_at - self._pacing_coalescing_slack_seconds(candidate)
                )
                if release_at <= now:
                    # An already-eligible session should be in ready. Avoid
                    # turning a state race into an extra scheduler delay.
                    continue
                proposed_batch = [*batch, candidate]
                latest_safe_start = self._latest_safe_batch_start(proposed_batch, now=now)
                if release_at + _PACING_RENDEZVOUS_WAKE_GUARD_SECONDS <= latest_safe_start and (
                    held_batch_waiter is None
                    or release_at - now + _PACING_RENDEZVOUS_WAKE_GUARD_SECONDS <= deadline_wait
                ):
                    rendezvous_waits.append(release_at - now + _PACING_RENDEZVOUS_WAKE_GUARD_SECONDS)

        if held_batch_waiter is not None:
            # A held B=2 may only wait for a specifically viable third peer;
            # otherwise launch the safe pair without consuming more slack.
            if deadline_wait <= 0 or not rendezvous_waits:
                return 0.0
            return min(deadline_wait, *rendezvous_waits)
        if deadline_wait > 0:
            # The timeout is persistent across condition wakeups. A known peer
            # may wake us sooner, but never extends the caller's max wait.
            return min(deadline_wait, *rendezvous_waits) if rendezvous_waits else deadline_wait
        if rendezvous_waits:
            # Earliest compatible release minimizes queueing; the condition
            # wait is followed by a full readiness/deadline revalidation.
            return min(rendezvous_waits)
        return legacy_wait

    def _latest_safe_batch_start(self, batch: Sequence[_ABotWorldLiveKitSession], *, now: float | None = None) -> float:
        """Return the latest launch time that still meets every playout deadline."""
        if not batch:
            return float("-inf")
        effective_now = time.monotonic() if now is None else now
        predicted_compute_seconds = self._estimated_batch_compute_seconds(batch)
        return min(self._session_deadline(state, effective_now) for state in batch) - predicted_compute_seconds

    def _estimated_batch_compute_seconds(self, batch: Sequence[_ABotWorldLiveKitSession]) -> float:
        """Conservatively estimate batch wall time from offline priors or observed work."""
        batch_size = len(batch)
        observed = self._batch_compute_estimates.get(batch_size)
        if observed is None:
            singleton_seconds = max((state.last_compute_seconds for state in batch), default=0.0)
            observed = singleton_seconds * batch_size
        return observed * self.batch_compute_safety_factor

    @staticmethod
    def _queued_video_payloads(state: _ABotWorldLiveKitSession) -> int:
        """Return generated chunks not yet taken by the real-time publisher.

        ``latest`` output intentionally evicts stale payloads, so Queue.full()
        cannot express a prefetch bound. The preview is not generated video and
        must not delay the latency-critical first chunk. Keeping at most one
        queued chunk makes it the only chunk ahead of the one being played.
        """
        with state.output_queue.mutex:
            queued = sum(item.get("type") == "chunk" for item in state.output_queue.queue)
        with state.lock:
            return queued + len(state.pending_async_outputs)

    def _policy_batch_block_reason(
        self,
        state: _ABotWorldLiveKitSession,
        now: float,
    ) -> str | None:
        """Return why an externally reserved one-shot is not safe to run.

        ``push_batch`` is an execution boundary, not merely a control update:
        a lease may have waited in the parent/worker IPC queues after the
        policy snapshot was taken. Rechecking the same queue and publisher
        credit gates used by ``_ready_sessions`` prevents a stale lease from
        producing another chunk that would be evicted immediately.
        """

        if not self.output_gate_enabled:
            return None

        if state.config["delivery_mode"] == "lossless" and state.output_queue.full():
            return "lossless_output_queue_full"
        if state.config["delivery_mode"] != "latest":
            return None

        frame_credit_enabled = self._uses_publisher_frame_credit(state)
        buffered_video_payloads = 0 if frame_credit_enabled else self._queued_video_payloads(state)
        pacing_ready_at = self._frame_credit_ready_at(state, now) if frame_credit_enabled else state.pacing_ready_at
        pacing_ready = now + self._pacing_coalescing_slack_seconds(state) >= pacing_ready_at
        if buffered_video_payloads:
            return "queued_video_payload"
        if not pacing_ready:
            return "publisher_frame_credit" if frame_credit_enabled else "pacing_deadline"
        return None

    def _select_batch(
        self,
        ready: Sequence[_ABotWorldLiveKitSession],
        *,
        now: float | None = None,
    ) -> list[_ABotWorldLiveKitSession]:
        if not ready:
            return []
        if self.scheduler_mode == "round_robin":
            return self._select_round_robin_session(ready)
        for state in ready:
            with state.lock:
                if state.deadline_batch_force_singleton:
                    return [state]
        if getattr(ready[0].pipeline_session, "migration_transfer_in_progress", False):
            return [ready[0]]
        pivot_key = self._batch_key(ready[0])
        batch = [
            state
            for state in ready
            if not getattr(state.pipeline_session, "migration_transfer_in_progress", False)
            and self._batch_key(state) == pivot_key
        ][: self.max_batch_size]
        if len(batch) <= 1:
            return batch

        # First chunks are latency-critical but intentionally retain their
        # same-turn coalescing behavior. Lossless sessions are paced by their
        # consumer queues rather than a playout deadline. Only a batch made
        # entirely of already-playing latest-mode sessions has a deadline that
        # makes a larger batch potentially worse than two singleton turns.
        if any(state.scheduled_chunks == 0 or state.config["delivery_mode"] != "latest" for state in batch):
            return batch

        selected_at = time.monotonic() if now is None else now
        if selected_at <= self._latest_safe_batch_start(batch, now=selected_at):
            return batch

        # The earliest state owns the earliest playout deadline because ready
        # is deadline-sorted. Do not let an observed slow B>1 execution turn
        # an otherwise feasible pair of B=1 continuations into an avoidable
        # playout miss.
        return [batch[0]]

    def _select_round_robin_session(
        self,
        ready: Sequence[_ABotWorldLiveKitSession],
    ) -> list[_ABotWorldLiveKitSession]:
        """Pick one runnable session, rotating ownership after every block.

        This follows TurboServe's ``LocalRoundRobinStepScheduler`` rather than
        sorting by a deadline or waiting to form a micro-batch.
        """
        ready_by_id = {state.session_id: state for state in ready}
        for _ in range(len(self._round_robin_order)):
            session_id = self._round_robin_order.popleft()
            state = self._sessions.get(session_id)
            if state is None:
                continue
            self._round_robin_order.append(session_id)
            if session_id in ready_by_id:
                return [ready_by_id[session_id]]
        return []

    def _discard_from_round_robin(self, session_id: str) -> None:
        self._round_robin_order = deque(value for value in self._round_robin_order if value != session_id)

    def _uses_relative_rope(self) -> bool:
        """Return the DiT RoPE mode, failing closed for unknown adapters.

        Process-NCCL keeps the concrete ABot pipeline in a child process, so
        its parent-side transport adapter cannot expose ``denoise_stage``.
        Such adapters publish the same read-only capability directly via
        ``uses_relative_rope``; local adapters continue to use the concrete
        DiT field below.
        """
        capability = getattr(self.pipeline, "uses_relative_rope", None)
        if capability is not None:
            return bool(capability)
        denoise_stage = getattr(self.pipeline, "denoise_stage", None)
        dit = getattr(denoise_stage, "dit", None)
        return bool(getattr(dit, "use_relative_rope", False))

    def _batch_key(self, state: _ABotWorldLiveKitSession) -> tuple[object, ...]:
        return self._batch_key_for_fidelity(state, state.motivation_fidelity or "")

    def _batch_key_for_fidelity(self, state: _ABotWorldLiveKitSession, fidelity: str) -> tuple[object, ...]:
        session = state.pipeline_session
        if self.execution_granularity == "step":
            # The step lane regroups admitted chunks at every DiT boundary and
            # its attention handles per-row windows, cursors and timesteps, so
            # a policy lease only needs a common chunk shape.
            return (
                "step",
                int(state.config["control_latent_frames"]),
                session.next_latent_frame == 0,
                tuple(session.first_frame_latent.shape),
            )
        local_end = 0
        if session.self_cache:
            value = session.self_cache[0]["local_end_index"]
            local_end = int(value.item()) if isinstance(value, torch.Tensor) else int(value)
        # The native batch path collates K/V rows and permits per-session
        # ``global_end_index`` values; it restores each cursor after applying
        # the common update delta. Relative-RoPE reindexes the retained KV
        # window locally, so equal local layout is sufficient here. Absolute
        # RoPE instead receives one scalar ``current_start`` for the entire
        # model call and must retain exact global frame alignment.
        position_key: int | None = None
        if not self._uses_relative_rope():
            position_key = int(session.next_latent_frame)
        return (
            int(state.config["control_latent_frames"]),
            session.next_latent_frame == 0,
            position_key,
            local_end,
            tuple(session.first_frame_latent.shape),
            fidelity,
        )

    def _submit_vae_decode(
        self,
        latents: torch.Tensor,
        session: ABotWorldInteractiveSession,
    ) -> concurrent.futures.Future[ABotWorldDecodedBatch]:
        """Queue one session row for the serialized, cross-session TAeW batch."""

        state = session.taew_decode_state
        if state is None:
            future: concurrent.futures.Future[ABotWorldDecodedBatch] = concurrent.futures.Future()
            future.set_exception(RuntimeError(f"ABot session {session.session_id} has no TAeW decode state"))
            return future
        if self._vae_decode_queue is None:
            future: concurrent.futures.Future[ABotWorldDecodedBatch] = concurrent.futures.Future()
            future.set_exception(RuntimeError("pipeline has no TAeW decode stage"))
            return future
        return self._vae_decode_queue.submit(latents, session.session_id, state)

    def _chain_decode_postprocess(
        self,
        state: _ABotWorldLiveKitSession,
        decode_future: concurrent.futures.Future[ABotWorldDecodedBatch],
    ) -> concurrent.futures.Future[list[list[Image.Image]]]:
        """Start CPU conversion only after an asynchronous TAeW batch row lands."""

        chained: concurrent.futures.Future[list[list[Image.Image]]] = concurrent.futures.Future()

        def on_decode(done: concurrent.futures.Future[ABotWorldDecodedBatch]) -> None:
            try:
                result = done.result()
                # The model boundary returned before decode, so account for
                # generated frames at the actual decoder completion boundary.
                with state.lock:
                    state.pipeline_session.emitted_frames += result.frames_per_session
                postprocess = self._submit_frame_postprocess(result.decoded)
            except BaseException as exc:
                chained.set_exception(exc)
                return

            def on_postprocess(converted: concurrent.futures.Future[list[list[Image.Image]]]) -> None:
                try:
                    chained.set_result(converted.result())
                except BaseException as exc:
                    chained.set_exception(exc)

            postprocess.add_done_callback(on_postprocess)

        decode_future.add_done_callback(on_decode)
        return chained

    def _submit_frame_postprocess(self, decoded: torch.Tensor) -> concurrent.futures.Future[list[list[Image.Image]]]:
        """Convert one decoded GPU batch outside the model scheduler thread."""

        self._postprocess_slots.acquire()

        def convert() -> list[list[Image.Image]]:
            try:
                converter = getattr(self.pipeline, "tensor2video_batch", None)
                if not callable(converter):
                    # Keep lightweight test adapters and older model plugins
                    # compatible while the native ABot pipeline uses the
                    # single-transfer implementation.
                    return [self.pipeline.tensor2video(decoded[index]) for index in range(decoded.shape[0])]
                return converter(decoded)
            finally:
                self._postprocess_slots.release()

        try:
            return self._postprocess_executor.submit(convert)
        except BaseException:
            self._postprocess_slots.release()
            raise

    def _drain_async_output(self, state: _ABotWorldLiveKitSession) -> None:
        """Publish completed frame conversions in per-session sequence order."""

        while True:
            with state.lock:
                if not state.pending_async_outputs:
                    return
                pending = state.pending_async_outputs[0]
                if not pending.future.done():
                    return
                state.pending_async_outputs.popleft()
            try:
                converted = pending.future.result()
                frames = converted[pending.batch_index]
                payload = dict(pending.payload)
                payload["frames"] = frames
                published = self._put_output(state, payload)
                if not published:
                    with state.lock:
                        active = state.active
                        state.last_error = "ABot output queue rejected a completed step chunk"
                    if active:
                        self._put_output(
                            state,
                            {"type": "error", "error": state.last_error, "timestamp": time.time()},
                        )
            except Exception as exc:
                logger.exception("ABot output postprocess failed for session %s", state.session_id)
                with state.lock:
                    state.last_error = str(exc)
                self._put_output(
                    state,
                    {"type": "error", "error": str(exc), "timestamp": time.time()},
                )
            finally:
                with self._scheduler_condition:
                    self._scheduler_condition.notify_all()

    def _commit_chunk_pacing_locked(
        self,
        state: _ABotWorldLiveKitSession,
        *,
        frame_count: int,
        completed_at: float,
        observed_compute_seconds: float,
    ) -> None:
        """Advance the session's playout deadline and next pacing admission."""
        chunk_duration_seconds = max(1, frame_count) / int(state.config["fps"])
        previous_compute_seconds = state.last_compute_seconds
        state.next_chunk_index += 1
        state.next_playout_deadline = max(state.next_playout_deadline, completed_at) + chunk_duration_seconds
        state.last_chunk_duration_seconds = chunk_duration_seconds
        state.last_compute_seconds = observed_compute_seconds
        if state.config["delivery_mode"] == "latest":
            if state.scheduled_chunks <= 1:
                # The first chunk is latency-critical; immediately allow one
                # successor once the publisher has taken this chunk.
                state.pacing_ready_at = completed_at
            else:
                # Start the next block early enough to meet the start of the
                # sole prefetched block, but never run before this block ends.
                predicted_compute_seconds = (
                    max(observed_compute_seconds, previous_compute_seconds) * self.batch_compute_safety_factor
                )
                next_chunk_playout_start = state.next_playout_deadline - chunk_duration_seconds
                state.pacing_ready_at = max(completed_at, next_chunk_playout_start - predicted_compute_seconds)
        else:
            state.pacing_ready_at = completed_at
        state.ready_since = completed_at if state.controls else None

    @staticmethod
    def _clear_executed_policy_job(state: _ABotWorldLiveKitSession, executed_job_id: str | None) -> None:
        with state.lock:
            if executed_job_id is not None and state.motivation_one_shot and state.motivation_job_id == executed_job_id:
                state.controls.clear()
                state.ready_since = None
                state.motivation_one_shot = False
                state.motivation_job_id = None
                state.motivation_kind = None
                state.motivation_fidelity = None

    def _execute_batch(
        self,
        batch: Sequence[_ABotWorldLiveKitSession],
        controls: Sequence[dict[str, bool]],
        *,
        members: Sequence[_PolicyBatchMember] | None = None,
    ) -> None:
        # ``selected_*`` measures the scheduler boundary. The model interval is
        # intentionally narrower: it begins immediately before the real
        # generate_next_block(s) call, so a timeline is a truthful GPU-work
        # interval rather than an IPC/queue approximation.
        selected_at = time.monotonic()
        selected_wall_time = time.time()
        model_started_at: float | None = None
        model_started_wall_time: float | None = None
        control_latent_frames: int | None = None
        fidelity: ABotWorldFidelity | None = None
        raw_generated: ABotWorldGeneratedBatch | None = None
        if members is None:
            execution_members = tuple(
                _PolicyBatchMember(
                    job_id=state.motivation_job_id,
                    kind=state.motivation_kind,
                    fidelity=state.motivation_fidelity,
                    ready_at=state.ready_since,
                )
                for state in batch
            )
        else:
            execution_members = tuple(members)
            if len(execution_members) != len(batch):
                raise RuntimeError("ABot policy batch metadata does not match its session count")
        executed_motivation_job_ids = [member.job_id for member in execution_members]
        session_traces = [
            self._new_dispatch_session_trace(state, applied_controls, selected_at=selected_at, member=member)
            for state, applied_controls, member in zip(batch, controls, execution_members, strict=True)
        ]
        try:
            for state in batch:
                if not state.pipeline_session.is_resident:
                    self.pipeline.restore_interactive_session(state.pipeline_session)
            frame_counts = {int(state.config["control_latent_frames"]) for state in batch}
            if len(frame_counts) != 1:
                raise RuntimeError("ABot scheduler selected an incompatible latent-frame batch")
            control_latent_frames = next(iter(frame_counts))
            fidelity_names = {member.fidelity for member in execution_members}
            if len(fidelity_names) > 1:
                raise RuntimeError("ABot scheduler selected an incompatible fidelity batch")
            fidelity_name = next(iter(fidelity_names))
            if fidelity_name:
                fidelity = ABotWorldFidelity.from_profile_name(fidelity_name)
            model_started_at = time.monotonic()
            model_started_wall_time = time.time()
            generate_kwargs = {"control_latent_frames": control_latent_frames}
            if fidelity is not None:
                generate_kwargs["fidelity"] = fidelity
            raw_generator = getattr(self.pipeline, "generate_next_blocks_raw", None)
            if callable(raw_generator):
                raw_generated = raw_generator(
                    [state.pipeline_session for state in batch],
                    list(controls),
                    **generate_kwargs,
                )
                # Every rank participates in model execution, but only the
                # output rank owns decoded RGB frames.  Keep the historical
                # empty result contract on other ranks and never submit an
                # empty decoded tensor to the host postprocess executor.
                results = None if self.pipeline.is_output_rank else [[] for _ in batch]
            elif len(batch) == 1:
                results = [
                    self.pipeline.generate_next_block(
                        batch[0].pipeline_session,
                        controls[0],
                        **generate_kwargs,
                    )
                ]
            else:
                results = self.pipeline.generate_next_blocks(
                    [state.pipeline_session for state in batch],
                    list(controls),
                    **generate_kwargs,
                )
            # Cache writes can be queued on auxiliary CUDA streams by the
            # attention/model backend.  The migration path snapshots those
            # tensors immediately after this call; fence the whole device so
            # the exported KV cursors and data are stable before we publish
            # the compute-complete boundary to the scheduler.
            model_device = getattr(self.pipeline, "device", None)
            if model_device is not None:
                model_device = torch.device(model_device)
                if model_device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(model_device)
        except Exception as exc:
            completed_at = time.monotonic()
            completed_wall_time = time.time()
            self._emit_dispatch_trace(
                selected_at=selected_at,
                selected_wall_time=selected_wall_time,
                model_started_at=model_started_at,
                model_started_wall_time=model_started_wall_time,
                completed_at=completed_at,
                completed_wall_time=completed_wall_time,
                session_traces=session_traces,
                control_latent_frames=control_latent_frames,
                stage_metrics={},
                outcome="error",
                error=repr(exc),
            )
            logger.exception(
                "ABot TurboServe batch generation failed: sessions=%s",
                [item.session_id for item in batch],
            )
            for state in batch:
                with state.lock:
                    state.last_error = str(exc)
                    state.active = False
                    state.pipeline_session.lifecycle = ABotWorldSessionLifecycle.FAILED
                self._put_output(state, {"type": "error", "error": str(exc), "timestamp": time.time()})
        else:
            completed_at = time.monotonic()
            completed_wall_time = time.time()
            stage_metrics_callback = getattr(self.pipeline, "last_stage_metrics", None)
            self._last_stage_metrics = dict(stage_metrics_callback()) if callable(stage_metrics_callback) else {}
            observed_compute_seconds = completed_at - selected_at
            previous_estimate = self._batch_compute_estimates.get(len(batch), 0.0)
            # Keep a service-run high-water mark so a transient fast batch
            # cannot make a later rendezvous overrun a playout deadline.
            self._batch_compute_estimates[len(batch)] = max(
                observed_compute_seconds,
                previous_estimate,
            )
            self._workload_detector.record_chunk(observed_compute_seconds, completed_at)
            self._batch_count += 1
            self._batch_item_count += len(batch)
            self._maximum_batch_size = max(self._maximum_batch_size, len(batch))
            pending_outputs: list[tuple[_ABotWorldLiveKitSession, dict[str, Any]]] = []
            async_output_entries: list[tuple[_ABotWorldLiveKitSession, _AsyncChunkOutput]] = []
            postprocess_future = (
                self._submit_frame_postprocess(raw_generated.decoded)
                if raw_generated is not None and self.pipeline.is_output_rank
                else None
            )
            for batch_index, (trace, state, applied_controls, executed_job_id) in enumerate(
                zip(session_traces, batch, controls, executed_motivation_job_ids, strict=True)
            ):
                frames = results[batch_index] if results is not None else None
                frame_count = (
                    len(frames) if frames is not None else int(raw_generated.frames_per_session)  # type: ignore[union-attr]
                )
                # Resolve the provider key before taking the per-session lock.
                # The default provider looks the session up under
                # ``_sessions_lock``; doing that while holding ``state.lock``
                # would invert the lock order used by pull_chunks().
                compatibility_key = self.batch_compatibility_provider.batch_compatibility_key(
                    state.session_id,
                    fidelity=state.motivation_fidelity,
                )
                with state.lock:
                    queue_wait = float(trace.get("queue_wait_seconds", 0.0))
                    state.total_queue_wait_seconds += queue_wait
                    state.total_compute_seconds += completed_at - selected_at
                    state.scheduled_chunks += 1
                    state.batch_items += len(batch)
                    payload = {
                        "type": "chunk",
                        "index": state.next_chunk_index,
                        "fps": int(state.config["fps"]),
                        "timestamp": time.time(),
                        "controls": sorted(applied_controls),
                        # Deferred native output is filled by the ordered
                        # conversion callback below. Legacy adapters retain
                        # the synchronous frame list here.
                        "frames": frames if frames is not None else None,
                        "scheduler": {
                            "batch_size": len(batch),
                            "fidelity": fidelity.name if fidelity is not None else None,
                            # The parent Motivation bridge must commit the
                            # exact lease that produced this output.  Session
                            # identity alone is insufficient after rollback,
                            # migration, or delayed IPC delivery because a
                            # newer lease for the same retained session may
                            # already exist by the time an old event arrives.
                            "motivation_job_id": executed_job_id,
                            "motivation_kind": trace.get("motivation_kind"),
                            "queue_wait_seconds": round(queue_wait, 6),
                            "compute_seconds": round(completed_at - selected_at, 6),
                            **self._last_stage_metrics,
                        },
                    }
                    self._commit_chunk_pacing_locked(
                        state,
                        frame_count=frame_count,
                        completed_at=completed_at,
                        observed_compute_seconds=observed_compute_seconds,
                    )
                    self._finish_dispatch_session_trace(
                        trace,
                        state,
                        frame_count,
                        compatibility_key=compatibility_key,
                    )
                # A policy lease represents one model invocation. Clear the
                # service-local held controls before exposing output to the
                # bridge, so a next heartbeat cannot be accidentally erased.
                self._clear_executed_policy_job(state, executed_job_id)
                if postprocess_future is None:
                    pending_outputs.append((state, payload))
                else:
                    payload.pop("frames", None)
                    async_output_entries.append(
                        (
                            state,
                            _AsyncChunkOutput(
                                future=postprocess_future,
                                batch_index=batch_index,
                                frame_count=frame_count,
                                payload=payload,
                            ),
                        )
                    )
            # The model invocation is complete for every member at this point.
            # Clear the whole physical batch before exposing any output to the
            # parent bridge; otherwise its completion callback can reserve the
            # next lease while a sibling still appears locally in flight.
            with self._scheduler_condition:
                for state in batch:
                    with state.lock:
                        state.in_flight = False
                self._scheduler_condition.notify_all()
            # Publish the compute boundary before putting payloads on the
            # output queues.  The parent policy can then release the physical
            # GPU reservation while LiveKit/publisher transport drains, while
            # the session lease remains in flight until its output commits.
            self._emit_dispatch_trace(
                selected_at=selected_at,
                selected_wall_time=selected_wall_time,
                model_started_at=model_started_at,
                model_started_wall_time=model_started_wall_time,
                completed_at=completed_at,
                completed_wall_time=completed_wall_time,
                session_traces=session_traces,
                control_latent_frames=control_latent_frames,
                stage_metrics=self._last_stage_metrics,
                outcome="ok",
            )
            for state, payload in pending_outputs:
                self._put_output(state, payload)
            if async_output_entries:
                # Append all entries before registering callbacks. If the
                # conversion finishes immediately, callback execution still
                # observes the complete per-session ordering queue.
                for state, pending in async_output_entries:
                    with state.lock:
                        state.pending_async_outputs.append(pending)
                for state, _ in async_output_entries:
                    postprocess_future.add_done_callback(  # type: ignore[union-attr]
                        lambda _future, target=state: self._drain_async_output(target)
                    )
        finally:
            with self._scheduler_condition:
                for state in batch:
                    with state.lock:
                        state.in_flight = False
                self._scheduler_condition.notify_all()

    def _put_output(
        self,
        state: _ABotWorldLiveKitSession,
        payload: dict[str, Any],
        *,
        _hold_idle: bool = True,
    ) -> bool:
        """Enqueue one payload while keeping idle prefetch off the visible FIFO."""
        payload_type = str(payload.get("type", ""))
        with state.lock:
            if not state.active and payload_type not in _TERMINAL_OUTPUT_TYPES:
                return False
            scheduler_metadata = payload.get("scheduler")
            motivation_kind = (
                str(scheduler_metadata.get("motivation_kind", "")) if isinstance(scheduler_metadata, Mapping) else ""
            )
            is_idle_chunk = payload_type == "chunk" and motivation_kind == "idle"
            is_action_chunk = payload_type == "chunk" and motivation_kind == "action"
            if _hold_idle and is_idle_chunk and (state.hold_idle_output or state.idle_resume_pending):
                # The scheduler allows only one outstanding idle chunk per
                # session, so this deque remains bounded in normal operation.
                # Keep a latest-mode replacement defensive for delayed output.
                if state.held_idle_payloads:
                    state.held_idle_payloads.popleft()
                    state.dropped_video_payloads += 1
                state.held_idle_payloads.append(payload)
                return True
            if is_action_chunk and state.idle_resume_pending:
                # The scheduler may activate this action from the compute
                # callback before the previous idle thread publishes its
                # payload. Promote that payload first to preserve task order.
                self._promote_held_idle(state)
                state.idle_resume_pending = False
                state.hold_idle_output = False
            if not state.output_queue.full():
                state.output_queue.put_nowait(payload)
                state.output_available_event.set()
                state.output_queue_high_watermark = max(
                    state.output_queue_high_watermark,
                    state.output_queue.qsize(),
                )
                return True
            if state.config.get("delivery_mode", "latest") == "lossless":
                return False

            discarded = False
            # Queue consumers run on a different thread; manipulate the backing
            # deque only while Queue's mutex is held so latest-mode eviction
            # cannot race with get()/put().
            with state.output_queue.mutex:
                queued = state.output_queue.queue
                if payload_type in _VIDEO_OUTPUT_TYPES:
                    for item in tuple(queued):
                        if item.get("type") in _VIDEO_OUTPUT_TYPES:
                            queued.remove(item)
                            state.output_queue.unfinished_tasks = max(0, state.output_queue.unfinished_tasks - 1)
                            state.output_queue.not_full.notify()
                            state.dropped_video_payloads += 1
                            discarded = True
                            break
                    if not discarded:
                        state.dropped_video_payloads += 1
                        return False
                elif payload_type in _TERMINAL_OUTPUT_TYPES:
                    for item in tuple(queued):
                        if item.get("type") in _VIDEO_OUTPUT_TYPES:
                            queued.remove(item)
                            state.output_queue.unfinished_tasks = max(0, state.output_queue.unfinished_tasks - 1)
                            state.output_queue.not_full.notify()
                            state.dropped_video_payloads += 1
                            discarded = True
                            break
                    if not discarded and queued:
                        queued.popleft()
                        state.output_queue.unfinished_tasks = max(0, state.output_queue.unfinished_tasks - 1)
                        state.output_queue.not_full.notify()
                        state.dropped_status_payloads += 1
                else:
                    state.dropped_status_payloads += 1
                    return False
            state.output_queue.put_nowait(payload)
            state.output_available_event.set()
            state.output_queue_high_watermark = max(state.output_queue_high_watermark, state.output_queue.qsize())
            return True

    def _session(self, session_id: str) -> _ABotWorldLiveKitSession | None:
        with self._sessions_lock:
            return self._sessions.get(session_id)

    def _load_image(self, config: Mapping[str, object]) -> Image.Image:
        image_value = config.get("image", config.get("image_path", self.default_session_config.get("image_path")))
        if isinstance(image_value, Image.Image):
            return image_value.convert("RGB")
        if not isinstance(image_value, str) or not image_value:
            raise ValueError("ABot-World requires an input image, image_path, or data URL")
        if image_value.startswith("data:"):
            try:
                encoded = image_value.split(",", 1)[1]
            except IndexError as exc:
                raise ValueError("Input image data URL is missing its payload") from exc
            if len(encoded) > (_MAX_INPUT_IMAGE_BYTES * 4 // 3) + 4:
                raise ValueError("Input image exceeds the 10 MiB decoded size limit")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("Input image data URL is not valid base64") from exc
            if len(raw) > _MAX_INPUT_IMAGE_BYTES:
                raise ValueError("Input image exceeds the 10 MiB decoded size limit")
            with Image.open(io.BytesIO(raw)) as image:
                return image.convert("RGB")
        path = Path(image_value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"ABot input image does not exist: {path}")
        with Image.open(path) as image:
            return image.convert("RGB")

    @staticmethod
    def _canonical_control(value: object) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Unsupported ABot control: {value!r}")
        control = _CONTROL_ALIASES.get(value, _CONTROL_ALIASES.get(value.lower()))
        if control is None or control not in _VALID_CONTROLS:
            raise ValueError(f"Unsupported ABot control: {value!r}")
        return control

    @classmethod
    def _canonical_controls(cls, values: list[object]) -> set[str]:
        return {cls._canonical_control(value) for value in values}

    @staticmethod
    def _payload_frame_count(payload: Mapping[str, object]) -> int:
        """Return video-frame count without treating previews/status as playout."""

        frames = payload.get("frames")
        if isinstance(frames, Sequence) and not isinstance(frames, str | bytes | bytearray):
            return len(frames)
        return 0

    @classmethod
    def _queued_video_frames(cls, state: _ABotWorldLiveKitSession) -> int:
        """Return Fq: generated chunk frames not yet dequeued by the publisher."""

        with state.output_queue.mutex:
            queued = sum(
                cls._payload_frame_count(item)
                for item in state.output_queue.queue
                if isinstance(item, Mapping) and item.get("type") == "chunk"
            )
        with state.lock:
            return queued + sum(item.frame_count for item in state.pending_async_outputs)

    def _uses_publisher_frame_credit(self, state: _ABotWorldLiveKitSession) -> bool:
        """Whether this continuation has an authoritative publisher credit."""

        return bool(
            self.output_gate_enabled
            and self.publisher_frame_credit_enabled
            and state.publisher_frame_tracking_enabled
            and state.config["delivery_mode"] == "latest"
            and state.scheduled_chunks > 0
        )

    def _publisher_frame_credit(self, state: _ABotWorldLiveKitSession) -> int:
        """Return Fi = Fq + Fp, frames not yet accepted by LiveKit."""

        return self._queued_video_frames(state) + state.publisher_unsubmitted_frames

    def _frame_credit_target_frames(self, state: _ABotWorldLiveKitSession) -> int:
        fps = max(1, int(state.config["fps"]))
        target_frames = self.publisher_frame_credit_target_frames
        if target_frames is None:
            target_frames = math.ceil(fps * self.publisher_frame_credit_target_seconds)
        return max(self.publisher_frame_credit_reserve_frames, target_frames)

    def _frame_credit_ready_at(self, state: _ABotWorldLiveKitSession, now: float) -> float:
        """Predict when an overfilled publisher buffer reaches its low watermark."""

        if not self._uses_publisher_frame_credit(state):
            return now
        frames_over_target = max(0, self._publisher_frame_credit(state) - self._frame_credit_target_frames(state))
        return now + frames_over_target / max(1, int(state.config["fps"]))

    def _session_deadline(self, state: _ABotWorldLiveKitSession, now: float) -> float:
        """Return completion deadline from real publisher credit or legacy pacing."""

        if not self._uses_publisher_frame_credit(state):
            return state.next_playout_deadline
        usable_frames = max(0, self._publisher_frame_credit(state) - self.publisher_frame_credit_reserve_frames)
        return now + usable_frames / max(1, int(state.config["fps"])) - self.publisher_frame_credit_guard_seconds

    def enable_publisher_frame_tracking(self, session_id: str) -> bool:
        """Enable publisher handoff tracking for a real-time transport.

        A generic pull consumer may never call capture_frame(). Tracking is
        therefore explicitly enabled by the LiveKit worker. The scheduler only
        consumes the resulting credit when ``publisher_frame_credit_enabled``
        is set, but migration always needs the handoff state to drain safely.
        """
        state = self._session(session_id)
        if state is None:
            return False
        with self._scheduler_condition, state.lock:
            if not state.active:
                return False
            if not state.publisher_frame_tracking_enabled:
                state.publisher_frame_tracking_enabled = True
                state.publisher_unsubmitted_frames = 0
                state.publisher_progress_sequence = -1
                state.publisher_progress_updated_at = None
            self._scheduler_condition.notify_all()
        return True

    def migration_drain_status(self, session_id: str) -> dict[str, int | bool]:
        """Return a source-side barrier snapshot for transport-safe migration.

        A caller uses this only after scheduler pause. It deliberately exposes
        queue emptiness separately from the parent transport's own drain state;
        together they prove that no generated payload or publisher-owned frame
        can be copied into a migrated session.
        """
        state = self._session(session_id)
        if state is None:
            raise KeyError(f"Unknown ABot session {session_id!r}")
        with self._scheduler_condition, state.lock:
            return {
                "in_flight": bool(state.in_flight),
                "output_queue_empty": state.output_queue.empty() and not state.pending_async_outputs,
                "held_idle_payloads": len(state.held_idle_payloads),
                "output_queue_discardable": state.config.get("delivery_mode", "latest") != "lossless",
                "publisher_unsubmitted_frames": int(state.publisher_unsubmitted_frames),
            }

    def report_publisher_frame_progress(
        self,
        session_id: str,
        *,
        event: str,
        frames_delta: int,
        sequence: int,
        observed_monotonic_seconds: float | None = None,
    ) -> bool:
        """Apply one monotonic publisher progress update.

        frames_delta is negative for both a frame accepted by LiveKit and an
        abandoned/dropped frame. It is deliberately a delta: dequeue is
        accounted atomically in pull_chunks(), so no empty-queue race can make
        the scheduler believe that the publisher has no remaining video.
        """
        if event not in {"submitted", "dropped", "abandoned"}:
            raise ValueError(f"Unsupported publisher progress event: {event!r}")
        if frames_delta > 0:
            raise ValueError("publisher progress frames_delta must be non-positive")
        state = self._session(session_id)
        if state is None:
            return False
        with self._scheduler_condition, state.lock:
            if not state.active or not state.publisher_frame_tracking_enabled:
                return False
            if sequence <= state.publisher_progress_sequence:
                return False
            state.publisher_progress_sequence = int(sequence)
            state.publisher_progress_updated_at = (
                time.monotonic() if observed_monotonic_seconds is None else float(observed_monotonic_seconds)
            )
            previous = state.publisher_unsubmitted_frames
            state.publisher_unsubmitted_frames = max(0, previous + int(frames_delta))
            applied = previous - state.publisher_unsubmitted_frames
            if event == "submitted":
                state.publisher_frames_submitted += applied
            else:
                state.publisher_frames_abandoned += applied
            self._scheduler_condition.notify_all()
        return True
