"""Per-change response metrics for interactive ABot replays.

Definitions (all times on the replay clock, seconds):

* **TTFC** (SlackServe, arXiv 2606.15319 §7.1): session arrival to its first
  generated chunk. Sessions that never receive a chunk are reported as
  ``ttfc_missing`` instead of being dropped.
* **A2F-gen**: a *change* is an input whose non-empty control set differs
  from the session's previous non-empty set. It is answered by the first
  generated Job released at or after the change. If another change arrives
  before that Job is released, the earlier change is *superseded*: it is
  answered by newer controls and is counted separately, not as a latency
  sample. A change without an answer before departure is *unanswered*.
* **A2F-vis**: the same answer, measured at the moment its chunk starts
  playing under an in-order 12 FPS playout that starts at the first chunk and
  never skips buffered video (stalls when the buffer is empty).

``generated`` entries are ``(released_at, completed_at, frames)``.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_EPSILON = 1e-9

@dataclass
class SessionResponseLog:
    arrival: float
    departure: float | None = None
    changes: list[float] = field(default_factory=list)
    generated: list[tuple[float, float, int]] = field(default_factory=list)


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _distribution(values: Sequence[float], thresholds: Iterable[float] = ()) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
    }
    for threshold in thresholds:
        result[f"within_{threshold:g}s"] = (
            (sum(value <= threshold + _EPSILON for value in values) / len(values)) if values else None
        )
    return result


def _playout_starts(generated: Sequence[tuple[float, float, int]], fps: float) -> list[float]:
    """Return each chunk's visible start time, in completion order."""
    starts, cursor = [], -math.inf
    for _, completed, frames in sorted(generated, key=lambda item: item[1]):
        start = max(completed, cursor)
        starts.append(start)
        cursor = start + frames / fps
    return starts


def compute_response_metrics(
    sessions: dict[str, SessionResponseLog],
    *,
    warmup_seconds: float = 0.0,
    fps: float = 12.0,
    thresholds: Sequence[float] = (0.5, 1.0, 2.0),
) -> dict[str, object]:
    """Summarize TTFC, A2F-gen and A2F-vis; changes before ``warmup_seconds`` are excluded."""
    ttfc, a2f_gen, a2f_vis = [], [], []
    missing_ttfc = superseded = unanswered = changes_total = 0
    for log in sessions.values():
        chunks = sorted(log.generated, key=lambda item: item[1])
        end = log.departure if log.departure is not None else math.inf
        if chunks:
            ttfc.append(chunks[0][1] - log.arrival)
        else:
            missing_ttfc += 1
        by_release = sorted(log.generated, key=lambda item: item[0])
        releases = [item[0] for item in by_release]
        visible = dict(zip((item[1] for item in chunks), _playout_starts(chunks, fps), strict=True))
        changes = sorted(log.changes)
        for index, changed_at in enumerate(changes):
            if changed_at < warmup_seconds:
                continue
            changes_total += 1
            position = bisect.bisect_left(releases, changed_at - 1e-9)
            answer = by_release[position] if position < len(by_release) else None
            if answer is None or answer[1] > end:
                unanswered += 1
                continue
            following = changes[index + 1] if index + 1 < len(changes) else math.inf
            if following <= answer[0]:
                superseded += 1
                continue
            a2f_gen.append(answer[1] - changed_at)
            a2f_vis.append(visible[answer[1]] - changed_at)
    return {
        "ttfc_seconds": _distribution(ttfc, thresholds),
        "ttfc_missing_sessions": missing_ttfc,
        "a2f_gen_seconds": _distribution(a2f_gen, thresholds),
        "a2f_vis_seconds": _distribution(a2f_vis, thresholds),
        "changes": changes_total,
        "changes_superseded": superseded,
        "changes_unanswered": unanswered,
        # Answered-within-1s over every non-superseded change; unanswered
        # changes count as misses so starvation cannot inflate the rate.
        "a2f_gen_slo_1s_with_misses": (
            sum(value <= 1.0 + _EPSILON for value in a2f_gen) / (len(a2f_gen) + unanswered)
            if a2f_gen or unanswered
            else None
        ),
        "definition": __doc__.split("Definitions", 1)[1].strip() if __doc__ else "",
    }
