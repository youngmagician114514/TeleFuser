"""Write a unified ABot replay trace restricted to its first N sessions.

The unified replay input (``lifecycle_trace`` + ``control_trace``) keeps every
recorded event unchanged; this tool drops whole sessions so a smaller GPU pool
can be evaluated below saturation. Sessions are kept in arrival order, so the
remaining sessions see exactly their original timing and keys.

Example::

    python -m tools.validation.subset_abot_trace \\
        --trace /path/to/rapid_action_change.json --sessions 12 --output /tmp/rapid_12.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def subset_trace(trace: dict[str, Any], sessions: int) -> dict[str, Any]:
    lifecycle = trace["lifecycle_trace"]["events"]
    arrivals = sorted(
        (event for event in lifecycle if event["event"] == "session_arrival"),
        key=lambda event: (event["offset_seconds"], event["sequence"]),
    )
    if sessions < 1 or sessions > len(arrivals):
        raise ValueError(f"sessions must be in [1, {len(arrivals)}]")
    keep = {event["trace_session_id"] for event in arrivals[:sessions]}
    result = json.loads(json.dumps(trace))
    result["lifecycle_trace"]["events"] = [event for event in lifecycle if event["trace_session_id"] in keep]
    result["control_trace"]["events"] = [
        event for event in trace["control_trace"]["events"] if event["trace_session_id"] in keep
    ]
    for phase in result.get("phases", ()):
        if "target_users" in phase:
            phase["target_users"] = min(int(phase["target_users"]), sessions)
    result["name"] = f"{trace.get('name', 'trace')}_first{sessions}"
    result["subset"] = {
        "source_name": trace.get("name"),
        "kept_sessions": sorted(keep),
        "rule": "first N session arrivals; every event of kept sessions unchanged",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    result = subset_trace(json.loads(raw), args.sessions)
    result["subset"]["source_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sessions": args.sessions,
                "lifecycle_events": len(result["lifecycle_trace"]["events"]),
                "control_events": len(result["control_trace"]["events"]),
            }
        )
    )


if __name__ == "__main__":
    main()
