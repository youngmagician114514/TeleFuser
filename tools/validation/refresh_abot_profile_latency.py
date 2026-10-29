"""Re-measure the latency columns of an ABot offline profile with the serving path.

The original matrix timed ``generate_next_blocks``, which converts frames to
PIL synchronously.  The LiveKit service calls ``generate_next_blocks_raw`` and
converts frames on a background executor, so the scheduler-visible cost of a
chunk is the raw call: DiT, clean-KV commit and TAeW decode.  This tool keeps
every quality column of the input table and replaces only latency facts.

Each configuration runs ``B`` fresh sessions until their KV window is full,
then times ``--measure-blocks`` steady-state blocks with a device fence before
and after each call.

Example::

    python -m tools.validation.refresh_abot_profile_latency \\
        --profile /path/to/profile_evaluated.csv --model-root /path/to/ABot-World-0-5B-LF \\
        --image examples/data/1.png --output /path/to/profile_evaluated_raw.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

from examples.abot_world._loader import DEFAULT_PROMPT, get_pipeline
from telefuser.pipelines.abot_world.fidelity import ABotWorldFidelity
from telefuser.pipelines.abot_world.interactive import ABotWorldInteractivePipeline

_ACTIONS = ({"W": True}, {"W": True, "A": True}, {"D": True}, {"W": True, "D": True})
_FRAMES_PER_BLOCK = 12


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


@torch.inference_mode()
def _measure(pipeline, image: Image.Image, prompt: str, config: str, batch: int, args) -> dict[str, float]:
    fidelity = ABotWorldFidelity.from_profile_name(config)
    device = torch.device(pipeline.device)
    sessions = [
        pipeline.create_interactive_session(image, prompt, seed=args.seed + index, session_id=f"profile-{config}-{index}")
        for index in range(batch)
    ]
    try:
        prefill = math.ceil(fidelity.local_attn_size / 3) + 2
        for block in range(prefill):
            action = _ACTIONS[block % len(_ACTIONS)]
            pipeline.generate_next_blocks_raw(sessions, [action] * batch, control_latent_frames=3, fidelity=fidelity)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        latencies, dit, vae = [], [], []
        for block in range(args.measure_blocks):
            action = _ACTIONS[block % len(_ACTIONS)]
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            pipeline.generate_next_blocks_raw(sessions, [action] * batch, control_latent_frames=3, fidelity=fidelity)
            torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000.0)
            metrics = pipeline.last_stage_metrics()
            dit.append(float(metrics.get("denoise_seconds", 0.0)) * 1000.0)
            vae.append(float(metrics.get("vae_decode_seconds", 0.0)) * 1000.0)
        peak = torch.cuda.max_memory_allocated(device)
    finally:
        for session in sessions:
            pipeline.close_interactive_session(session)
        torch.cuda.empty_cache()
    mean = statistics.fmean(latencies)
    return {
        "latency_ms": mean,
        "latency_p95_ms": _percentile(latencies, 0.95),
        "latency_std_ms": statistics.pstdev(latencies),
        "FPS": batch * _FRAMES_PER_BLOCK / (mean / 1000.0),
        "per_session_FPS": _FRAMES_PER_BLOCK / (mean / 1000.0),
        "dit_ms": statistics.fmean(dit),
        "vae_decode_ms": statistics.fmean(vae),
        "raw_peak_memory_GB": peak / 1e9,
        "memory_GB": peak / 1e9,
        "memory_GiB": peak / 2**30,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--measure-blocks", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", nargs="*", default=None, help="Optional subset of config names")
    args = parser.parse_args()
    if args.measure_blocks < 1:
        parser.error("--measure-blocks must be a positive integer")
    if not torch.cuda.is_available():
        parser.error("profile refresh requires a CUDA GPU; use the remote H100 environment")

    with args.profile.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    extra = ["raw_peak_memory_GB", "previous_latency_ms", "latency_source", "latency_refreshed_at"]
    fieldnames += [name for name in extra if name not in fieldnames]

    pipeline = get_pipeline(model_root=args.model_root, pipeline_class=ABotWorldInteractivePipeline)
    image = Image.open(args.image).convert("RGB")
    refreshed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    selected = set(args.configs) if args.configs else None
    for row in rows:
        config = row["config"]
        if selected is not None and config not in selected:
            continue
        measured = _measure(pipeline, image, args.prompt, config, int(row["B"]), args)
        row["previous_latency_ms"] = row.get("latency_ms", "")
        for key, value in measured.items():
            row[key] = f"{value:.6f}"
        row["latency_source"] = "generate_next_blocks_raw (serving path, async postprocess excluded)"
        row["latency_refreshed_at"] = refreshed_at
        print(
            json.dumps(
                {"config": config, "previous_ms": float(row["previous_latency_ms"] or 0), **measured}, sort_keys=True
            ),
            flush=True,
        )
        # Write after every row so an interrupted run keeps measured rows.
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
