"""Shared phase queues, execution credits, and costed state locality.

Logical pool membership contains transport endpoints; it has no CUDA device
ordinals. Actors keep their local devices, while each causal phase request
may select any member whose memory and state-transfer costs permit it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class PhasePoolTask:
    session_id: str
    job_id: str
    window: int
    steps: int
    deadline: float
    rows: int = 3
    payload: Any = None
    # Fast-lane routing: a new session's first chunk or an intent change.
    # ``ready_at`` orders urgent tasks FIFO (release time of the Job).
    urgent: bool = False
    ready_at: float = 0.0


@dataclass(frozen=True)
class PhasePoolDispatch:
    rank: int
    tasks: tuple[PhasePoolTask, ...]
    predicted_seconds: float


@dataclass(frozen=True)
class PhaseStateCost:
    seconds: float = 0.0
    extra_bytes: int = 0


@dataclass
class SharedPhaseQueue:
    """Dispatch deadline-ordered cohorts using measured cost and state locality.

    One request per session is causally ready. Credits bound admitted dense
    rows, not the size of a hidden per-worker waiting queue. Compatible
    deadline prefixes are compared on every worker, including a cold worker
    when its state-copy cost can beat the warm owner's queue.
    """

    phase: str
    ranks: tuple[int, ...]
    pending: dict[str, PhasePoolTask] = field(default_factory=dict)
    active: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Fast/batch lanes. Empty ``fast_ranks`` keeps the original behaviour.
    # Urgent tasks are served FIFO on fast ranks, at most ``fast_rows`` rows
    # of urgent work per fast rank (3 = one chunk, no batching). A fast rank
    # takes ordinary work only while it has no urgent task and none is
    # waiting; urgent tasks spill to batch ranks after ``urgent_spill_seconds``.
    fast_ranks: frozenset[int] = frozenset()
    fast_rows: int = 3
    urgent_spill_seconds: float | None = None
    # Emergent lanes (no dedicated fast ranks): urgent tasks are dispatched
    # FIFO first, each to the rank with the least urgent work already
    # admitted. Workers lead every step with urgent rows and fill the rest
    # with ordinary rows, so any rank acts as a fast lane exactly while it
    # holds urgent work and as a batch rank otherwise.
    urgent_priority: bool = False
    # None keeps normal compatible cohorting; one disables cross-session
    # BubbleBatch while preserving each Job's sibling rows.
    max_batch_tasks: int | None = None
    urgent_active: dict[str, int] = field(default_factory=dict)
    lane_counts: dict[str, int] = field(default_factory=dict)

    def submit(self, task: PhasePoolTask) -> None:
        if task.session_id in self.pending or task.session_id in self.active:
            raise ValueError(f"Session {task.session_id} already owns a {self.phase} phase request")
        self.pending[task.session_id] = task

    def cancel(self, session_id: str) -> None:
        self.pending.pop(session_id, None)

    def complete(self, session_id: str, rank: int) -> None:
        if self.active[session_id][0] != rank:
            raise RuntimeError("A phase completion came from a different execution worker")
        del self.active[session_id]
        self.urgent_active.pop(session_id, None)

    def _count(self, key: str) -> None:
        self.lane_counts[key] = self.lane_counts.get(key, 0) + 1

    def _activate(self, task: PhasePoolTask, rank: int, reserve: Callable[[PhasePoolTask, int], None]) -> None:
        reserve(task, rank)
        del self.pending[task.session_id]
        self.active[task.session_id] = (rank, task.rows)
        if task.urgent:
            self.urgent_active[task.session_id] = rank

    def _dispatch_urgent(
        self,
        loads: Mapping[int, Any],
        *,
        now: float,
        state_cost: Callable[[PhasePoolTask, int], PhaseStateCost | None],
        reserve: Callable[[PhasePoolTask, int], None],
    ) -> list[PhasePoolDispatch]:
        """Serve urgent tasks FIFO on fast ranks; spill an aged head to batch ranks.

        Without fast ranks (``urgent_priority``) every rank is a candidate and
        urgent rows are capped only by the rank's slots.
        """
        result = []
        emergent = not self.fast_ranks
        candidates = sorted(self.ranks) if emergent else sorted(self.fast_ranks)
        for task in sorted(
            (item for item in self.pending.values() if item.urgent), key=lambda item: (item.ready_at, item.job_id)
        ):
            best = None
            for rank in candidates:
                load = loads[rank]
                urgent_rows = sum(
                    self.active[sid][1] for sid, owner in self.urgent_active.items() if owner == rank
                )
                occupied = sum(rows for worker, rows in self.active.values() if worker == rank)
                if occupied + task.rows > load.slots or (not emergent and urgent_rows + task.rows > self.fast_rows):
                    continue
                copy = state_cost(task, rank)
                if copy is None:
                    continue
                order = (urgent_rows, copy.seconds, load.outstanding_seconds, rank)
                if best is None or order < best[0]:
                    best = (order, rank)
            if best is None and emergent:
                break  # FIFO: wait for any rank to free rows
            if best is None:
                aged = self.urgent_spill_seconds is not None and now - task.ready_at >= self.urgent_spill_seconds
                if not aged:
                    # FIFO: a later urgent task never overtakes the waiting head.
                    break
                for rank in self.ranks:
                    if rank in self.fast_ranks:
                        continue
                    load = loads[rank]
                    occupied = sum(rows for worker, rows in self.active.values() if worker == rank)
                    copy = state_cost(task, rank)
                    if occupied + task.rows > load.slots or copy is None:
                        continue
                    order = (load.outstanding_seconds + copy.seconds, rank)
                    if best is None or order < best[0]:
                        best = (order, rank)
                if best is None:
                    break
                self._count("urgent_spilled_to_batch")
            else:
                self._count("urgent_prioritized" if emergent else "urgent_on_fast")
            rank = best[1]
            load = loads[rank]
            seconds = task.steps * load.seconds(self.phase, task.window, task.rows)
            self._activate(task, rank, reserve)
            load.outstanding_seconds += seconds
            load.queued_jobs += 1
            result.append(PhasePoolDispatch(rank, (task,), seconds))
        return result

    def dispatch(
        self,
        loads: Mapping[int, Any],
        *,
        now: float,
        state_cost: Callable[[PhasePoolTask, int], PhaseStateCost | None],
        reserve: Callable[[PhasePoolTask, int], None],
        affinity: Callable[[PhasePoolTask, int], int] | None = None,
    ) -> list[PhasePoolDispatch]:
        result = []
        lanes = bool(self.fast_ranks) or self.urgent_priority
        if lanes:
            result.extend(self._dispatch_urgent(loads, now=now, state_cost=state_cost, reserve=reserve))
        while self.pending:
            best = None
            urgent_waiting = lanes and any(task.urgent for task in self.pending.values())
            for rank in self.ranks:
                if rank in self.fast_ranks and (urgent_waiting or rank in self.urgent_active.values()):
                    # A fast rank flows to batch work only while no urgent
                    # task is waiting for it or running on it.
                    continue
                load = loads[rank]
                occupied = sum(rows for worker, rows in self.active.values() if worker == rank)
                available = load.slots - occupied
                if available < 3:
                    continue
                feasible = []
                for task in self.pending.values():
                    if lanes and task.urgent:
                        continue
                    copy = state_cost(task, rank)
                    if copy is not None:
                        feasible.append((task, copy))
                feasible.sort(key=lambda pair: (pair[0].deadline, pair[0].job_id))
                selected, rows, extra_bytes = [], 0, 0
                for task, copy in feasible:
                    if self.max_batch_tasks is not None and len(selected) >= self.max_batch_tasks:
                        break
                    rows += task.rows
                    extra_bytes += copy.extra_bytes
                    if rows > available or load.reserved_bytes + extra_bytes > load.kv_budget_bytes:
                        break
                    selected.append((task, copy))
                    count = len(selected)
                    duration = (
                        sum(
                            item.rows * item.steps * load.seconds(self.phase, item.window, rows) for item, _ in selected
                        )
                        / rows
                    )
                    # Copies may overlap another worker's compute; within
                    # this candidate account for every requested state copy.
                    finish = load.outstanding_seconds + sum(cost.seconds for _, cost in selected) + duration
                    lateness = sum(max(0.0, now + finish - item.deadline) for item, _ in selected) / count
                    # Affinity (lower is better) keeps a session on the rank
                    # that already holds its state/decoder when that costs no
                    # lateness, avoiding a hand-off on the critical path.
                    sticky = sum(affinity(item, rank) for item, _ in selected) if affinity else 0
                    order = (lateness, sticky, finish / count, finish, tuple(item.job_id for item, _ in selected), rank)
                    if best is None or order < best[0]:
                        best = (order, PhasePoolDispatch(rank, tuple(item for item, _ in selected), duration))
            if best is None:
                break
            choice = best[1]
            if lanes:
                self._count("ordinary_on_fast" if choice.rank in self.fast_ranks else "ordinary_on_batch")
            for task in choice.tasks:
                self._activate(task, choice.rank, reserve)
            # Reserve before evaluating another worker/candidate. All queue
            # predictions share the same physical timeline and credit count.
            loads[choice.rank].outstanding_seconds += choice.predicted_seconds
            loads[choice.rank].queued_jobs += len(choice.tasks)
            result.append(choice)
        return result


def plan_inflight_preemption(
    queue: SharedPhaseQueue,
    loads: Mapping[int, Any],
    *,
    moving: Mapping[str, Any],
    fits: Callable[[str, int], bool] = lambda session_id, rank: True,
) -> list[tuple[str, int, int]]:
    """Choose ordinary chunks to move mid-denoise from fast lanes to batch ranks.

    A fast rank that flowed into batch work keeps ordinary chunks it admitted
    while idle. Once urgent work is running there or waiting for a fast lane,
    those chunks pause at step boundaries; moving them to a batch rank with
    free rows lets them keep progressing and frees the fast lane. Returns
    ``(session_id, fast_rank, batch_rank)`` without mutating the queue.
    """
    if not queue.fast_ranks:
        return []
    urgent_waiting = any(task.urgent for task in queue.pending.values())
    occupied = {rank: 0 for rank in queue.ranks}
    for rank, rows in queue.active.values():
        occupied[rank] = occupied.get(rank, 0) + rows
    batch_ranks = [rank for rank in queue.ranks if rank not in queue.fast_ranks]
    moves = []
    for fast in sorted(queue.fast_ranks):
        if not (urgent_waiting or fast in queue.urgent_active.values()):
            continue
        ordinary = sorted(
            sid
            for sid, (rank, _) in queue.active.items()
            if rank == fast and sid not in queue.urgent_active and sid not in moving
        )
        for sid in ordinary:
            rows = queue.active[sid][1]
            targets = [
                rank for rank in batch_ranks if occupied[rank] + rows <= loads[rank].slots and fits(sid, rank)
            ]
            if not targets:
                break
            target = min(targets, key=lambda rank: (loads[rank].outstanding_seconds, occupied[rank], rank))
            occupied[target] += rows
            occupied[fast] -= rows
            moves.append((sid, fast, target))
    return moves


def select_fast_ranks(denoise_ranks: tuple[int, ...], count: int) -> frozenset[int]:
    """Use the highest-numbered denoise ranks as fast lanes; keep at least one batch rank."""
    if count <= 0:
        return frozenset()
    if count >= len(denoise_ranks):
        raise ValueError("Fast lanes require at least one remaining batch denoise rank")
    return frozenset(sorted(denoise_ranks)[-count:])


def is_urgent_job(job: Any, chunk_start: int) -> bool:
    """A session's first action chunk or its first action after a pause.

    Mirrors ``ActionJob.urgent``; ``chunk_start == 0`` keeps a session's
    first generated chunk urgent even for callers that construct jobs
    without pause tracking. A changed intent alone is not urgent.
    """
    return job.kind == "action" and (chunk_start == 0 or bool(getattr(job, "resumed", False)))


def state_copy_seconds(
    *, source: int, destination: int, byte_count: int, observations: Mapping[tuple[int, int], tuple[int, float]]
) -> float:
    """Use actual pair transfer observations, with a conservative cold start."""
    if source == destination or not byte_count:
        return 0.0
    amount, seconds = observations.get((source, destination), (0, 0.0))
    # This is an admission estimate only. It never removes state-transfer
    # dependencies and is replaced by measured byte/time rates as they arrive.
    bandwidth = amount / seconds if amount and seconds > 0 else 20_000_000_000
    return byte_count / bandwidth
