"""Process-isolated LiveKit model workers."""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import os
import time
import uuid
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from typing import Any

from telefuser.service.security.security_validator import SecurityLevel
from telefuser.utils.logging import logger

from .config import LiveKitServeConfig
from .dispatch_trace import DispatchTraceWriter
from .node_agent import NodeAgentMigrationRequest, NodeAgentMigrationResult
from .session_registry import SessionRecord
from .topology import WorkerEndpoint
from .worker import WorkerEventSink

_WORKER_SHUTDOWN_TIMEOUT_SECONDS = 60.0
_WORKER_START_TIMEOUT_SECONDS = 600.0
_COMMAND_TIMEOUT_SECONDS = 15.0
_PROCESS_JOIN_TIMEOUT_SECONDS = 10.0
_PROCESS_MONITOR_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True)
class ProcessWorkerSpec:
    """Serializable configuration for one isolated model worker."""

    worker_id: str
    gpu_ids: list[str]
    node_id: str = "node-0"
    node_address: str | None = None
    rank: int | None = None


@dataclass
class _ProcessHandle:
    spec: ProcessWorkerSpec
    commands: Any
    process: BaseProcess


# Preserve the private name used by existing local tests and experiment code.
_DispatchTraceWriter = DispatchTraceWriter


class ProcessLiveKitWorkerPool:
    """Run one model replica per spawned process and keep the API process model-free."""

    def __init__(
        self,
        specs: list[ProcessWorkerSpec],
        *,
        config: LiveKitServeConfig,
        pipeline_file: str,
        event_sink: WorkerEventSink,
        security_level: SecurityLevel | None = None,
        initial_workers: int | None = None,
        context: BaseContext | None = None,
        worker_target: Any = None,
    ) -> None:
        if not specs:
            raise ValueError("Process worker pool requires at least one worker")
        if initial_workers is not None and not 1 <= initial_workers <= len(specs):
            raise ValueError("initial_workers must be within the configured worker pool")
        self._specs = {spec.worker_id: spec for spec in specs}
        self._config = config
        self._pipeline_file = pipeline_file
        self._event_sink = event_sink
        self._security_level = security_level
        self._initial_workers = initial_workers
        self._context = context or multiprocessing.get_context("spawn")
        self._worker_target = worker_target or _process_worker_main
        self._events = self._context.Queue()
        self._handles: dict[str, _ProcessHandle] = {}
        self._active_workers: set[str] = set()
        self._stopping_workers: set[str] = set()
        self._session_workers: dict[str, str] = {}
        self._pipeline_routes: dict[str, str] = {}
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_workers: dict[str, str] = {}
        self._startup: dict[str, asyncio.Future[None]] = {}
        self._event_task: asyncio.Task | None = None
        self._monitor_task: asyncio.Task | None = None
        self._scale_lock = asyncio.Lock()
        self._started = False
        self._closing = False
        self._skip_validation = False
        trace_path_value = getattr(self._config, "dispatch_trace_path", None)
        trace_path = trace_path_value.strip() if isinstance(trace_path_value, str) else ""
        self._dispatch_trace = (
            DispatchTraceWriter(
                trace_path,
                max_events=int(getattr(self._config, "dispatch_trace_max_events", 10_000)),
                workers={worker_id: list(spec.gpu_ids) for worker_id, spec in self._specs.items()},
            )
            if trace_path
            else None
        )

    def worker_endpoint(self, worker_id: str) -> WorkerEndpoint:
        """Return the stable node-qualified endpoint for a local worker."""
        try:
            spec = self._specs[worker_id]
        except KeyError as exc:
            raise KeyError(f"unknown worker {worker_id!r}") from exc
        return WorkerEndpoint(
            worker_id=spec.worker_id,
            node_id=spec.node_id,
            gpu_ids=tuple(spec.gpu_ids),
            address=spec.node_address,
            rank=spec.rank,
        )

    def worker_endpoints(self) -> tuple[WorkerEndpoint, ...]:
        """Return all local worker endpoints in deterministic order."""
        return tuple(self.worker_endpoint(worker_id) for worker_id in self._specs)

    async def migrate_session_remote(
        self,
        request: NodeAgentMigrationRequest,
    ) -> NodeAgentMigrationResult:
        """Reject remote migration until a node-agent transport is attached.

        Keeping this explicit avoids accidentally sending a remote GPU ordinal
        to the node-local NCCL router.  ``NCCLProcessLiveKitWorkerPool`` can
        override this hook once its node-agent RPC is connected.
        """
        raise RuntimeError(
            "cross-node session migration requires a distributed worker pool "
            f"for {request.source_node_id}->{request.target_node_id}"
        )

    async def start(self, *, skip_validation: bool = False) -> None:
        """Spawn and wait for the configured initial replica set."""
        if self._started:
            return
        self._started = True
        self._skip_validation = skip_validation
        self._event_task = asyncio.create_task(self._event_loop(), name="livekit-process-events")
        self._monitor_task = asyncio.create_task(self._monitor_loop(), name="livekit-process-monitor")
        target = self._initial_workers or len(self._specs)
        try:
            await self.scale_to(target)
        except Exception:
            await self.aclose()
            raise
        for worker_id in self._specs:
            if worker_id not in self._active_workers:
                self._event_sink.on_worker_status(worker_id, "stopped")

    def start_session(self, record: SessionRecord) -> None:
        """Submit one retained LiveKit session to its owning process."""
        if not self._started or self._closing:
            raise RuntimeError("LiveKit process worker pool is not accepting sessions")
        if record.worker_id is None:
            raise RuntimeError(f"Session {record.session_id} has no assigned worker")
        if record.worker_id not in self._active_workers:
            raise RuntimeError(f"Worker {record.worker_id} is not active")
        if record.session_id in self._session_workers:
            raise RuntimeError(f"Session {record.session_id} is already running")
        self._session_workers[record.session_id] = record.worker_id
        try:
            self._send(
                record.worker_id,
                {
                    "type": "start_session",
                    "record": record.model_dump(mode="python"),
                },
            )
        except Exception:
            self._session_workers.pop(record.session_id, None)
            raise

    def dispatch_batch(self, lease: Any, payloads: list[tuple[str, dict]]) -> None:
        """Send a policy-selected batch to one owning child process.

        The physical route is checked against the reserved candidate before
        enqueueing. The job/session metadata lets a child report an execution
        failure back to the Motivation bridge, which can then roll back the
        reservation even though IPC dispatch itself is asynchronous.
        """
        expected_worker_id = getattr(getattr(lease, "candidate", None), "gpu_id", None)
        job_ids = [str(job.job_id) for job in getattr(lease, "jobs", ())]
        session_ids = [str(session_id) for session_id, _ in payloads]
        grouped: dict[str, list[tuple[str, dict]]] = {}
        for session_id, chunk in payloads:
            worker_id = self._session_workers.get(session_id)
            if worker_id is None:
                raise RuntimeError(f"Session {session_id!r} is not assigned to a live worker")
            if expected_worker_id is not None and worker_id != expected_worker_id:
                raise RuntimeError(
                    f"Motivation owner mismatch for {session_id!r}: "
                    f"candidate={expected_worker_id!r} actual={worker_id!r}"
                )
            grouped.setdefault(worker_id, []).append((session_id, dict(chunk)))
        for worker_id, items in grouped.items():
            self._send(
                worker_id,
                {
                    "type": "dispatch_batch",
                    "items": items,
                    "motivation_job_ids": job_ids,
                    "motivation_session_ids": session_ids,
                },
            )

    async def stop_session(self, session_id: str) -> None:
        """Stop a child-owned room and wait for model-state cleanup."""
        worker_id = self._session_workers.get(session_id)
        if worker_id is None or worker_id not in self._active_workers:
            return
        await self._request(worker_id, "stop_session", session_id=session_id)

    async def scale_to(self, target_workers: int) -> int:
        """Spawn replicas or retire idle replicas until the target is reached."""
        if not self._started:
            raise RuntimeError("LiveKit process worker pool is not started")
        if not 1 <= target_workers <= len(self._specs):
            raise ValueError("target_workers must be within the configured worker pool")
        async with self._scale_lock:
            while len(self._active_workers) < target_workers:
                worker_id = next(worker_id for worker_id in self._specs if worker_id not in self._active_workers)
                await self._start_worker(worker_id)
            while len(self._active_workers) > target_workers:
                candidate = self._scale_in_candidate()
                if candidate is None:
                    break
                await self._stop_worker(candidate)
            return len(self._active_workers)

    def active_worker_count(self) -> int:
        return len(self._active_workers)

    def turboserve_snapshot(self) -> dict[str, object]:
        retained = {worker_id: 0 for worker_id in self._specs}
        for worker_id in self._session_workers.values():
            retained[worker_id] += 1
        return {
            "routes": dict(self._pipeline_routes),
            "retained_sessions_by_worker": retained,
            "active_workers": sorted(self._active_workers),
            "configured_workers": len(self._specs),
            "migration_supported": False,
            "dispatch_trace": (
                self._dispatch_trace.snapshot()
                if getattr(self, "_dispatch_trace", None) is not None
                else {"enabled": False}
            ),
        }

    async def aclose(self) -> None:
        """Stop children, terminate unresponsive processes, and close IPC resources."""
        if self._closing:
            return
        self._closing = True
        for worker_id in tuple(self._active_workers):
            with contextlib.suppress(Exception):
                await self._stop_worker(worker_id)
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task
        if self._event_task is not None:
            self._events.put({"type": "pool_stop"})
            with contextlib.suppress(asyncio.CancelledError):
                await self._event_task
        self._monitor_task = None
        self._event_task = None
        for future in self._pending.values():
            if not future.done():
                future.set_exception(RuntimeError("LiveKit process worker pool closed"))
        self._pending.clear()
        self._pending_workers.clear()
        self._startup.clear()
        _close_queue(self._events)
        trace = getattr(self, "_dispatch_trace", None)
        if trace is not None:
            trace.close()
        self._started = False
        self._closing = False

    async def _start_worker(self, worker_id: str) -> None:
        spec = self._specs[worker_id]
        commands = self._context.Queue()
        security_name = self._security_level.name if self._security_level is not None else None
        process = self._context.Process(
            target=self._worker_target,
            name=f"telefuser-{worker_id}",
            args=(
                spec,
                self._config.model_dump(mode="python"),
                self._pipeline_file,
                self._skip_validation,
                security_name,
                commands,
                self._events,
            ),
        )
        future = asyncio.get_running_loop().create_future()
        self._startup[worker_id] = future
        self._handles[worker_id] = _ProcessHandle(spec, commands, process)
        try:
            process.start()
        except Exception:
            self._startup.pop(worker_id, None)
            self._terminate_handle(worker_id)
            raise
        try:
            await asyncio.wait_for(future, timeout=_WORKER_START_TIMEOUT_SECONDS)
        except Exception:
            self._terminate_handle(worker_id)
            raise
        finally:
            self._startup.pop(worker_id, None)
        self._active_workers.add(worker_id)

    async def _stop_worker(self, worker_id: str) -> None:
        if worker_id not in self._handles:
            return
        self._stopping_workers.add(worker_id)
        try:
            try:
                await self._request(worker_id, "shutdown", timeout=_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning(f"Process worker did not shut down cleanly: worker={worker_id} error={exc}")
            handle = self._handles.get(worker_id)
            if handle is not None:
                await asyncio.to_thread(handle.process.join, _PROCESS_JOIN_TIMEOUT_SECONDS)
                if handle.process.is_alive():
                    self._terminate_handle(worker_id)
                else:
                    self._discard_handle(worker_id)
        finally:
            self._active_workers.discard(worker_id)
            self._stopping_workers.discard(worker_id)

    async def _request(
        self,
        worker_id: str,
        command_type: str,
        *,
        timeout: float = _COMMAND_TIMEOUT_SECONDS,
        **payload: Any,
    ) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._pending_workers[request_id] = worker_id
        try:
            self._send(worker_id, {"type": command_type, "request_id": request_id, **payload})
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending.pop(request_id, None)
            self._pending_workers.pop(request_id, None)

    def _send(self, worker_id: str, command: dict[str, Any]) -> None:
        handle = self._handles.get(worker_id)
        if handle is None or not handle.process.is_alive():
            raise RuntimeError(f"Worker process {worker_id} is not alive")
        handle.commands.put(command)

    async def _event_loop(self) -> None:
        while True:
            event = await asyncio.to_thread(self._events.get)
            if event.get("type") == "pool_stop":
                return
            self._dispatch_event(event)

    def _record_dispatch_trace(self, event: dict[str, Any]) -> None:
        """Persist one child-reported model invocation in the parent process."""
        trace = getattr(self, "_dispatch_trace", None)
        raw = event.get("trace")
        if trace is None or not isinstance(raw, dict):
            return
        gpu = event.get("gpu")
        record = dict(raw)
        record["worker_id"] = str(event.get("worker_id", "unknown"))
        record["gpu"] = dict(gpu) if isinstance(gpu, dict) else {}
        trace.append(record)

    @staticmethod
    def _trace_motivation_context(
        event: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, tuple[str, ...], tuple[str, ...], dict[str, str]]:
        """Extract stable job/session identifiers from one child trace event."""
        raw = event.get("trace")
        if not isinstance(raw, dict):
            return None, (), (), {}
        raw_sessions = raw.get("sessions", ())
        if not isinstance(raw_sessions, (list, tuple)):
            return raw, (), (), {}
        job_ids: list[str] = []
        session_ids: list[str] = []
        compatibility_keys: dict[str, str] = {}
        for item in raw_sessions:
            if not isinstance(item, dict):
                continue
            job_id = item.get("motivation_job_id")
            session_id = item.get("session_id")
            if job_id is not None and str(job_id) and str(job_id) not in job_ids:
                job_ids.append(str(job_id))
            if session_id is not None and str(session_id) and str(session_id) not in session_ids:
                session_ids.append(str(session_id))
            compatibility_key = item.get("batch_compatibility_key")
            if session_id is not None and isinstance(compatibility_key, str):
                compatibility_keys[str(session_id)] = compatibility_key
        return raw, tuple(job_ids), tuple(session_ids), compatibility_keys

    def _notify_model_compute_complete(self, event: dict[str, Any]) -> None:
        """Notify the Motivation bridge before model output transport drains.

        A dispatch trace is emitted by the child immediately after model
        compute.  Output messages can remain queued behind LiveKit/publisher
        work, so using ``model_output`` as the GPU-release boundary would
        serialize policy capacity on consumer latency.
        """
        raw, job_ids, session_ids, compatibility_keys = self._trace_motivation_context(event)
        if not isinstance(raw, dict) or raw.get("outcome") != "ok" or raw.get("error"):
            return
        if raw.get("motivation_boundary", raw.get("event_type") == "model_dispatch") is not True:
            return
        if not job_ids and not session_ids:
            return
        callback = getattr(getattr(self, "_event_sink", None), "on_motivation_compute_complete", None)
        if callable(callback):
            profile_timings = []
            duration = raw.get("model_duration_seconds")
            batch_size = raw.get("batch_size")
            worker_id = str(event.get("worker_id", ""))
            if isinstance(duration, (int, float)) and duration > 0 and isinstance(batch_size, int) and batch_size > 0:
                for item in raw.get("sessions", ()):
                    if isinstance(item, dict) and item.get("fidelity"):
                        profile_timings.append(
                            {
                                "batch_size": batch_size,
                                "fidelity": str(item["fidelity"]),
                                "gpu_id": str(item.get("gpu_id") or worker_id),
                                "latency_seconds": float(duration),
                            }
                        )
            callback_kwargs = {
                "job_ids": tuple(job_ids),
                "session_ids": tuple(session_ids),
                "compatibility_keys": compatibility_keys,
            }
            if profile_timings:
                callback_kwargs["profile_timings"] = tuple(profile_timings)
            callback(**callback_kwargs)

    def _notify_model_dispatch_failed(self, event: dict[str, Any]) -> None:
        """Roll back a Motivation lease when child model execution fails.

        Child services emit the same dispatch trace for successful and failed
        model invocations.  The success path is the compute boundary handled
        above; an error trace must instead release the reservation so one
        failed generation cannot strand a scheduler lease indefinitely.
        """
        raw, job_ids, session_ids, _ = self._trace_motivation_context(event)
        if not isinstance(raw, dict) or raw.get("outcome") == "ok":
            return
        if not job_ids and not session_ids:
            return
        callback = getattr(getattr(self, "_event_sink", None), "on_motivation_dispatch_failed", None)
        if callable(callback):
            callback(
                job_ids=tuple(job_ids),
                session_ids=tuple(session_ids),
                error=str(raw.get("error") or "model execution failed"),
            )

    def _handle_model_dispatch_trace(self, event: dict[str, Any]) -> None:
        """Apply the common child-compute trace contract for every transport."""
        self._record_dispatch_trace(event)
        self._notify_model_compute_complete(event)
        self._notify_model_dispatch_failed(event)

    def _dispatch_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "model_dispatch_trace":
            self._handle_model_dispatch_trace(event)
            return
        if event_type == "motivation_dispatch_failed":
            callback = getattr(self._event_sink, "on_motivation_dispatch_failed", None)
            if callable(callback):
                callback(
                    job_ids=tuple(str(value) for value in event.get("job_ids", ())),
                    session_ids=tuple(str(value) for value in event.get("session_ids", ())),
                    error=str(event.get("error", "physical batch dispatch failed")),
                )
            return
        worker_id = event.get("worker_id")
        if event_type == "worker_ready":
            future = self._startup.get(worker_id)
            if future is not None and not future.done():
                future.set_result(None)
            return
        if event_type == "worker_start_failed":
            error = RuntimeError(str(event.get("error", "worker startup failed")))
            future = self._startup.get(worker_id)
            if future is not None and not future.done():
                future.set_exception(error)
            self._event_sink.on_worker_status(worker_id, "failed")
            return
        if event_type == "command_result":
            future = self._pending.get(event.get("request_id"))
            if future is not None and not future.done():
                if event.get("error") is not None:
                    future.set_exception(RuntimeError(str(event["error"])))
                else:
                    future.set_result(event)
            return
        if event_type == "worker_status":
            self._event_sink.on_worker_status(worker_id, event["status"])
        elif event_type == "worker_capacity":
            self._event_sink.on_worker_capacity(worker_id, int(event["capacity"]), event.get("profile"))
        elif event_type == "session_status":
            self._event_sink.on_session_status(event["session_id"], event["status"], event.get("error"))
        elif event_type == "pipeline_session":
            session_id = event["session_id"]
            pipeline_session_id = event["pipeline_session_id"]
            self._pipeline_routes[pipeline_session_id] = worker_id
            self._event_sink.on_pipeline_session(session_id, pipeline_session_id)
        elif event_type == "session_finished":
            session_id = event["session_id"]
            self._session_workers.pop(session_id, None)
            for pipeline_session_id, owner in tuple(self._pipeline_routes.items()):
                if owner == worker_id and pipeline_session_id == event.get("pipeline_session_id"):
                    self._pipeline_routes.pop(pipeline_session_id, None)
            self._event_sink.on_session_finished(worker_id, session_id, event.get("error"))
        elif event_type == "control_received":
            callback = getattr(self._event_sink, "on_control_received", None)
            if callable(callback):
                callback(worker_id, event["session_id"])
        elif event_type == "chunk_published":
            callback = getattr(self._event_sink, "on_chunk_published", None)
            if callable(callback):
                callback(
                    worker_id,
                    event["session_id"],
                    int(event.get("frames", 0)),
                    event.get("first_frame_at"),
                )
        elif event_type == "model_output":
            callback = getattr(self._event_sink, "on_model_output", None)
            if callable(callback):
                callback(
                    worker_id,
                    event["session_id"],
                    event["payload"],
                    runtime_metrics=event.get("runtime_metrics"),
                    session_runtime_metrics=event.get("session_runtime_metrics"),
                )

    async def _monitor_loop(self) -> None:
        while True:
            await asyncio.sleep(_PROCESS_MONITOR_INTERVAL_SECONDS)
            for worker_id, handle in tuple(self._handles.items()):
                if handle.process.is_alive():
                    continue
                startup = self._startup.get(worker_id)
                if startup is not None:
                    if not startup.done():
                        startup.set_exception(
                            RuntimeError(f"Worker process exited during startup with code {handle.process.exitcode}")
                        )
                    self._discard_handle(worker_id)
                    continue
                if worker_id in self._stopping_workers:
                    error = None
                    if handle.process.exitcode not in (0, -15):
                        error = f"Worker process exited during shutdown with code {handle.process.exitcode}"
                    self._resolve_pending_requests(worker_id, error)
                    self._discard_handle(worker_id)
                    continue
                if worker_id not in self._active_workers:
                    continue
                self._handle_unexpected_exit(worker_id, handle.process.exitcode)

    def _handle_unexpected_exit(
        self,
        worker_id: str,
        exitcode: int | None,
        *,
        expected: bool = False,
    ) -> None:
        self._active_workers.discard(worker_id)
        self._event_sink.on_worker_status(worker_id, "stopped" if expected else "failed")
        error = None if expected else f"Worker process exited unexpectedly with code {exitcode}"
        self._resolve_pending_requests(worker_id, error)
        for session_id, owner in tuple(self._session_workers.items()):
            if owner == worker_id:
                self._session_workers.pop(session_id, None)
                self._event_sink.on_session_finished(worker_id, session_id, error)
        for pipeline_session_id, owner in tuple(self._pipeline_routes.items()):
            if owner == worker_id:
                self._pipeline_routes.pop(pipeline_session_id, None)
        self._discard_handle(worker_id)

    def _scale_in_candidate(self) -> str | None:
        busy = set(self._session_workers.values())
        return next(
            (
                worker_id
                for worker_id in reversed(tuple(self._specs))
                if worker_id in self._active_workers and worker_id not in busy
            ),
            None,
        )

    def _resolve_pending_requests(self, worker_id: str, error: str | None) -> None:
        for request_id, owner in tuple(self._pending_workers.items()):
            if owner != worker_id:
                continue
            future = self._pending.get(request_id)
            if future is None or future.done():
                continue
            if error is None:
                future.set_result({"type": "command_result", "worker_id": worker_id})
            else:
                future.set_exception(RuntimeError(error))

    def _terminate_handle(self, worker_id: str) -> None:
        handle = self._handles.get(worker_id)
        if handle is None:
            return
        if handle.process.is_alive():
            handle.process.terminate()
            handle.process.join(_PROCESS_JOIN_TIMEOUT_SECONDS)
            if handle.process.is_alive() and hasattr(handle.process, "kill"):
                handle.process.kill()
                handle.process.join(_PROCESS_JOIN_TIMEOUT_SECONDS)
        self._discard_handle(worker_id)

    def _discard_handle(self, worker_id: str) -> None:
        handle = self._handles.pop(worker_id, None)
        if handle is not None:
            _close_queue(handle.commands, join=False)


def _process_worker_main(
    spec: ProcessWorkerSpec,
    config_values: dict[str, Any],
    pipeline_file: str,
    skip_validation: bool,
    security_name: str | None,
    commands: Any,
    events: Any,
) -> None:
    """Child entrypoint; imports model-facing modules only after process spawn."""
    try:
        asyncio.run(
            _run_process_worker(
                spec,
                config_values,
                pipeline_file,
                skip_validation,
                security_name,
                commands,
                events,
            )
        )
    except BaseException as exc:
        events.put({"type": "worker_start_failed", "worker_id": spec.worker_id, "error": repr(exc)})
        raise
    finally:
        _close_queue(commands, join=False)
        _close_queue(events)


def _close_queue(ipc_queue: Any, *, join: bool = True) -> None:
    """Close one multiprocessing queue and wait for its local feeder thread."""
    if not join:
        with contextlib.suppress(Exception):
            ipc_queue.cancel_join_thread()
    with contextlib.suppress(Exception):
        ipc_queue.close()
    if join:
        with contextlib.suppress(Exception):
            ipc_queue.join_thread()


def _process_dispatch_trace_gpu_metadata(
    spec: ProcessWorkerSpec,
    *,
    logical_cuda_device: int | None,
    cuda_visible_devices: str | None = None,
) -> dict[str, int | str | None]:
    """Describe the physical CUDA lane without confusing CVD-local indices.

    A process launched as ``CUDA_VISIBLE_DEVICES=1`` sees that card as
    ``cuda:0``. The worker map therefore correctly contains ``0``, but an
    experiment timeline must label its lane as physical GPU 1.
    """

    configured_gpu_id = str(spec.gpu_ids[0]) if spec.gpu_ids else "unknown"
    logical = logical_cuda_device
    if logical is None:
        try:
            logical = int(configured_gpu_id)
        except ValueError:
            logical = None
    visible = cuda_visible_devices if cuda_visible_devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [value.strip() for value in visible.split(",") if value.strip()]
    physical_gpu_id = configured_gpu_id
    if logical is not None and 0 <= logical < len(visible_ids):
        physical_gpu_id = visible_ids[logical]
    return {
        "physical_gpu_id": physical_gpu_id,
        "configured_gpu_id": configured_gpu_id,
        "logical_cuda_device": logical,
    }


def _current_cuda_device_for_trace(spec: ProcessWorkerSpec) -> int | None:
    """Return the child CUDA-local device without making tracing mandatory."""

    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:  # pragma: no cover - diagnostic metadata must never stop serving
        pass
    try:
        return int(spec.gpu_ids[0]) if spec.gpu_ids else None
    except ValueError:
        return None


def _install_process_dispatch_trace_callback(
    *,
    service: Any,
    config: LiveKitServeConfig,
    spec: ProcessWorkerSpec,
    events: Any,
    logical_cuda_device: int | None,
) -> bool:
    """Forward audit records and Motivation compute boundaries to the parent.

    Motivation needs the callback even when JSONL auditing is disabled.  In a
    non-Motivation deployment, however, forwarding every ordinary batch over
    the process queue would add an avoidable IPC event per model invocation.
    Keep the callback installed (so the child setup is identical) but filter
    those records in the closure; policy-tagged records still cross the
    boundary, and an explicitly configured trace continues to receive every
    dispatch.
    """

    set_callback = getattr(service, "set_dispatch_trace_callback", None)
    if not callable(set_callback):
        return False
    trace_path_value = getattr(config, "dispatch_trace_path", None)
    trace_enabled = isinstance(trace_path_value, str) and bool(trace_path_value.strip())
    gpu = _process_dispatch_trace_gpu_metadata(spec, logical_cuda_device=logical_cuda_device)

    def forward_dispatch_trace(record: dict[str, Any]) -> None:
        if not trace_enabled:
            sessions = record.get("sessions")
            if not isinstance(sessions, (list, tuple)) or not any(
                isinstance(item, dict) and item.get("motivation_job_id") is not None for item in sessions
            ):
                return
        events.put(
            {
                "type": "model_dispatch_trace",
                "worker_id": spec.worker_id,
                "gpu": gpu,
                "trace": record,
            }
        )

    set_callback(forward_dispatch_trace)
    return True


async def _run_process_worker(
    spec: ProcessWorkerSpec,
    config_values: dict[str, Any],
    pipeline_file: str,
    skip_validation: bool,
    security_name: str | None,
    commands: Any,
    events: Any,
) -> None:
    from .multi_session_worker import MultiSessionLiveKitWorker
    from .pipeline_adapter import LiveKitPipelineAdapter
    from .token_service import LiveKitTokenService

    config = LiveKitServeConfig(**config_values)
    security_level = SecurityLevel[security_name] if security_name is not None else None
    sink = _ProcessEventSink(spec.worker_id, events)
    token_service = LiveKitTokenService(
        api_key=config.livekit_api_key,
        api_secret=config.livekit_api_secret,
        token_ttl=config.token_ttl,
    )
    worker = MultiSessionLiveKitWorker(
        worker_id=spec.worker_id,
        config=config,
        pipeline_file=pipeline_file,
        token_service=token_service,
        event_sink=sink,
        pipeline_adapter=LiveKitPipelineAdapter(security_level=security_level),
        gpu_num=max(1, len(spec.gpu_ids)),
        gpu_ids=spec.gpu_ids or None,
    )
    tasks: dict[str, asyncio.Task[None]] = {}
    await worker.start(skip_validation=skip_validation)
    service = getattr(getattr(worker.pipeline_adapter, "stream_service", None), "service", None)
    _install_process_dispatch_trace_callback(
        service=service,
        config=config,
        spec=spec,
        events=events,
        logical_cuda_device=_current_cuda_device_for_trace(spec),
    )
    events.put({"type": "worker_ready", "worker_id": spec.worker_id})
    try:
        while True:
            command = await asyncio.to_thread(commands.get)
            command_type = command["type"]
            request_id = command.get("request_id")
            try:
                if command_type == "start_session":
                    record = SessionRecord.model_validate(command["record"])
                    task = asyncio.create_task(worker.run_session(record), name=f"room-{record.session_id}")
                    tasks[record.session_id] = task
                    task.add_done_callback(
                        lambda done, sid=record.session_id: _consume_session_task(
                            tasks,
                            sid,
                            done,
                            worker_id=spec.worker_id,
                            events=events,
                        )
                    )
                elif command_type == "dispatch_batch":
                    items = [(str(session_id), dict(chunk)) for session_id, chunk in command["items"]]
                    try:
                        worker.dispatch_batch(items)
                    except Exception as exc:
                        if command.get("motivation_job_ids"):
                            events.put(
                                {
                                    "type": "motivation_dispatch_failed",
                                    "worker_id": spec.worker_id,
                                    "job_ids": [str(value) for value in command.get("motivation_job_ids", ())],
                                    "session_ids": [str(value) for value in command.get("motivation_session_ids", ())],
                                    "error": repr(exc),
                                }
                            )
                        raise
                elif command_type == "stop_session":
                    session_id = command["session_id"]
                    await worker.stop_session(session_id)
                    task = tasks.get(session_id)
                    if task is not None:
                        try:
                            await asyncio.wait_for(asyncio.shield(task), timeout=_COMMAND_TIMEOUT_SECONDS)
                        except asyncio.TimeoutError:
                            task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await task
                elif command_type == "shutdown":
                    for session_id in tuple(tasks):
                        await worker.stop_session(session_id)
                    pending = set()
                    if tasks:
                        _, pending = await asyncio.wait(tasks.values(), timeout=_COMMAND_TIMEOUT_SECONDS)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    await worker.stop()
                else:
                    raise ValueError(f"Unknown process-worker command {command_type!r}")
            except Exception as exc:
                if request_id is not None:
                    events.put(
                        {
                            "type": "command_result",
                            "worker_id": spec.worker_id,
                            "request_id": request_id,
                            "error": repr(exc),
                        }
                    )
                if command_type == "shutdown":
                    raise
            else:
                if request_id is not None:
                    events.put(
                        {
                            "type": "command_result",
                            "worker_id": spec.worker_id,
                            "request_id": request_id,
                        }
                    )
                if command_type == "shutdown":
                    return
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        with contextlib.suppress(Exception):
            await worker.stop()


def _consume_session_task(
    tasks: dict[str, asyncio.Task[None]],
    session_id: str,
    task: asyncio.Task[None],
    *,
    worker_id: str,
    events: Any,
) -> None:
    tasks.pop(session_id, None)
    if task.cancelled():
        return
    error = task.exception()
    if error is None:
        return
    events.put(
        {
            "type": "session_status",
            "worker_id": worker_id,
            "session_id": session_id,
            "status": "failed",
            "error": repr(error),
        }
    )
    events.put(
        {
            "type": "session_finished",
            "worker_id": worker_id,
            "session_id": session_id,
            "pipeline_session_id": None,
            "error": repr(error),
        }
    )


class _ProcessEventSink:
    """Serialize child lifecycle callbacks onto the parent event queue."""

    def __init__(self, worker_id: str, events: Any) -> None:
        self.worker_id = worker_id
        self.events = events
        self._pipeline_sessions: dict[str, str] = {}

    def on_worker_status(self, worker_id: str, status: str) -> None:
        self.events.put({"type": "worker_status", "worker_id": worker_id, "status": status})

    def on_worker_capacity(self, worker_id: str, capacity: int, profile: dict[str, object] | None = None) -> None:
        self.events.put(
            {
                "type": "worker_capacity",
                "worker_id": worker_id,
                "capacity": capacity,
                "profile": profile,
            }
        )

    def on_session_status(self, session_id: str, status: str, error: str | None = None) -> None:
        self.events.put(
            {
                "type": "session_status",
                "worker_id": self.worker_id,
                "session_id": session_id,
                "status": status,
                "error": error,
            }
        )

    def on_pipeline_session(self, session_id: str, pipeline_session_id: str) -> None:
        self._pipeline_sessions[session_id] = pipeline_session_id
        self.events.put(
            {
                "type": "pipeline_session",
                "worker_id": self.worker_id,
                "session_id": session_id,
                "pipeline_session_id": pipeline_session_id,
            }
        )

    def on_session_finished(self, worker_id: str, session_id: str, error: str | None = None) -> None:
        self.events.put(
            {
                "type": "session_finished",
                "worker_id": worker_id,
                "session_id": session_id,
                "pipeline_session_id": self._pipeline_sessions.pop(session_id, None),
                "error": error,
            }
        )

    def on_control_received(self, worker_id: str, session_id: str) -> None:
        self.events.put({"type": "control_received", "worker_id": worker_id, "session_id": session_id})

    def on_chunk_published(
        self, worker_id: str, session_id: str, frames: int, first_frame_at: float | None = None
    ) -> None:
        self.events.put(
            {
                "type": "chunk_published",
                "worker_id": worker_id,
                "session_id": session_id,
                "frames": frames,
                "first_frame_at": first_frame_at,
            }
        )

    def on_model_output(
        self,
        worker_id: str,
        session_id: str,
        payload: dict,
        runtime_metrics: dict | None = None,
        session_runtime_metrics: dict | None = None,
    ) -> None:
        self.events.put(
            {
                "type": "model_output",
                "worker_id": worker_id,
                "session_id": session_id,
                "payload": payload,
                "runtime_metrics": runtime_metrics,
                "session_runtime_metrics": session_runtime_metrics,
            }
        )
