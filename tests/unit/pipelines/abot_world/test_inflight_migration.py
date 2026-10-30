"""Mid-denoise latent-step migration between single-GPU paged actors is exact."""

from __future__ import annotations

import pytest
import torch

from telefuser.pipelines.abot_world.fidelity import ABotWorldFidelity

from .test_latent_parallel_runtime import _stage
from .test_latent_step_runtime import _pipelines

_ACTIONS = ({"W": True}, {"D": True}, {"W": True, "A": True}, {"S": True})


def _drain(runtime) -> torch.Tensor:
    outputs = []
    while runtime.has_pending:
        outputs.extend(runtime.step())
    assert len(outputs) == 1
    return outputs[0].decoded


@pytest.mark.parametrize("profile", ("b1_s4_w18_rho0_bf16", "b1_s2_w6_rho0_bf16"))
@pytest.mark.parametrize("migrate_after", (0, 1, 2, "refresh"))
@torch.inference_mode()
def test_inflight_migration_matches_uninterrupted_generation(profile, migrate_after):
    torch.set_num_threads(1)
    stage = _stage()
    reference_pipeline, source_pipeline = _pipelines(stage, count=1)
    _, target_pipeline = _pipelines(stage, count=0)
    reference = next(iter(reference_pipeline._interactive_sessions.values()))
    session = next(iter(source_pipeline._interactive_sessions.values()))
    sid = session.session_id
    fidelity = ABotWorldFidelity.from_profile_name(profile)
    runtimes = [
        pipeline.create_continuous_runtime(max_batch_size=3, granularity="latent_step", local_execution=True)
        for pipeline in (reference_pipeline, source_pipeline, target_pipeline)
    ]
    expected_rt, source_rt, target_rt = runtimes

    # Two warm chunks give the migrated chunk real (and, for W6, trimmed) history.
    for chunk in range(2):
        expected_rt.submit(reference, _ACTIONS[chunk], fidelity=fidelity)
        source_rt.submit(session, _ACTIONS[chunk], fidelity=fidelity)
        assert torch.equal(_drain(source_rt), _drain(expected_rt))

    expected_rt.submit(reference, _ACTIONS[2], fidelity=fidelity)
    source_rt.submit(session, _ACTIONS[2], fidelity=fidelity)
    steps = fidelity.denoise_steps if migrate_after == "refresh" else migrate_after
    for _ in range(steps):
        assert source_rt.step() == []
    task = source_rt._requests[sid]
    assert task.step_index == steps and task.refreshing == (steps == fidelity.denoise_steps)

    payload = source_rt.export_inflight(sid)
    assert not source_rt.has_pending and sid not in source_rt._requests
    target_rt.import_inflight(sid, payload, seed=0)
    source_rt.release_session(sid, materialize=False)
    assert sid not in source_rt._sessions

    migrated = target_pipeline._interactive_sessions[sid]
    assert torch.equal(_drain(target_rt), _drain(expected_rt))
    assert torch.equal(migrated.generator.get_state(), reference.generator.get_state())
    assert migrated.next_latent_frame == reference.next_latent_frame

    # Later chunks on the target keep matching: KV pages and cursors moved intact.
    for chunk in (3, 0):
        expected_rt.submit(reference, _ACTIONS[chunk], fidelity=fidelity)
        target_rt.submit(migrated, _ACTIONS[chunk], fidelity=fidelity)
        assert torch.equal(_drain(target_rt), _drain(expected_rt))
    for runtime in runtimes[::2]:
        runtime.close(materialize=False)


@torch.inference_mode()
def test_inflight_export_requires_an_admitted_task_and_paged_actor():
    torch.set_num_threads(1)
    _, pipeline = _pipelines(_stage(), count=1)
    session = next(iter(pipeline._interactive_sessions.values()))
    paged = pipeline.create_continuous_runtime(max_batch_size=3, granularity="latent_step", local_execution=True)
    with pytest.raises(RuntimeError, match="no in-flight"):
        paged.export_inflight(session.session_id)
    dense = pipeline.create_continuous_runtime(max_batch_size=3, granularity="latent_step")
    with pytest.raises(RuntimeError, match="single-GPU paged"):
        dense.export_inflight(session.session_id)
