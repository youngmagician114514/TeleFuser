"""The LiveKit service's DiT-step execution lane on a tiny real ABot DiT."""

from __future__ import annotations

import queue
import time
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from telefuser.pipelines.abot_world.service import ABotWorldLiveKitService

from .test_latent_parallel_runtime import _stage
from .test_latent_step_runtime import _pipelines


def _pipeline():
    _, pipeline = _pipelines(_stage(), count=0)
    first, prompt = torch.randn(4, 1, 4, 4), torch.randn(1, 4, 16)
    pipeline.preload_models = lambda: None
    pipeline.preprocess_image = lambda *args: torch.zeros(3, 8, 8)
    pipeline.vae_stage = SimpleNamespace(process=lambda *args, **kwargs: (first.clone(), None))
    pipeline.text_encoding_stage = SimpleNamespace(process=lambda *args: [prompt.clone()])
    pipeline.taew_decode_stage.create_decode_state = object
    pipeline.taew_decode_stage.warmup_first_frame = lambda *args: None
    return pipeline


def _service(**kwargs) -> ABotWorldLiveKitService:
    torch.set_num_threads(1)
    service = ABotWorldLiveKitService(
        _pipeline(),
        default_session_config={"prompt": "world", "control_latent_frames": 3},
        output_gate_enabled=False,
        max_batch_size=4,
        execution_granularity="step",
        **kwargs,
    )
    service._load_image = lambda config: Image.new("RGB", (8, 8))
    service._capacity_profile = {"effective_capacity": 4}
    return service


def _next_chunk(service: ABotWorldLiveKitService, session_id: str, timeout: float = 60.0) -> dict:
    state = service._session(session_id)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            payload = state.output_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if payload.get("type") == "chunk":
            return payload
        if payload.get("type") == "error":
            raise AssertionError(payload["error"])
    raise AssertionError(f"no chunk for {session_id}")


def test_step_lane_generates_ordered_chunks_and_releases_sessions():
    service = _service()
    service.start()
    try:
        for session_id in ("a", "b"):
            service.create_session({"session_id": session_id})
            service.push_chunk(session_id, {"type": "control_state", "controls": ["W"]})
        for session_id in ("a", "b"):
            indices = [_next_chunk(service, session_id)["index"] for _ in range(3)]
            assert indices == sorted(indices) and len(set(indices)) == 3
        chunk = _next_chunk(service, "a")
        assert chunk["scheduler"]["execution_granularity"] == "step"
        assert chunk["scheduler"]["dit_steps"] >= 5  # four denoise steps plus the clean-KV refresh
        assert len(chunk["frames"]) == 12
        runtime = service._step_runtime
        assert runtime is not None and service._step_waves > 0
        # Mixed-step batching: two sessions share at least some waves.
        assert service._step_rows > 3 * service._step_waves
        service.close_session("b")
        assert "b" not in runtime._sessions and "b" not in runtime._requests
    finally:
        service.stop(close_pipeline=False)
    assert not service._step_tasks and not service._step_runtime._requests


def test_changed_controls_preempt_other_tasks_at_step_boundaries():
    service = _service()
    service.start()
    try:
        for session_id in ("steady", "turning"):
            service.create_session({"session_id": session_id})
            service.push_chunk(session_id, {"type": "control_state", "controls": ["W"]})
        for session_id in ("steady", "turning"):
            _next_chunk(service, session_id)
        before = service._step_preemptive_waves
        service.push_chunk("turning", {"type": "control_state", "controls": ["D"]})
        deadline = time.monotonic() + 60
        answer = None
        while answer is None and time.monotonic() < deadline:
            payload = _next_chunk(service, "turning")
            if payload["controls"] == ["D"]:
                answer = payload
        assert answer is not None and answer["scheduler"]["urgent"] is True
        assert service._step_preemptive_waves > before
    finally:
        service.stop(close_pipeline=False)


def test_step_lane_rejects_migration_and_partial_chunks():
    service = _service()
    try:
        with pytest.raises(ValueError, match="control_latent_frames=3"):
            service.create_session({"session_id": "short", "control_latent_frames": 1})
        with pytest.raises(RuntimeError, match="step execution mode"):
            service._quiesce_migration("missing", 0.1)
    finally:
        service.stop(close_pipeline=False)
    with pytest.raises(ValueError, match="execution_granularity"):
        ABotWorldLiveKitService(_pipeline(), execution_granularity="layer")
