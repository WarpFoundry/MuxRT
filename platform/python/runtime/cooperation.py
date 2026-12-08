"""Read the instance-owned scheduling hint at a model's cooperative boundaries."""

import mmap
import os
from time import perf_counter

_page = None


def attach():
    global _page
    path = os.environ.get("MUXRT_WORKER_YIELD_PAGE")
    page = None
    if path:
        with open(path, "rb") as stream:
            page = mmap.mmap(stream.fileno(), 1, access=mmap.ACCESS_READ)
    previous, _page = _page, page
    if previous is not None:
        previous.close()


def yield_channel_attached():
    """Whether a dispatcher can signal this worker between committed device segments."""
    return _page is not None


def yield_requested():
    return _page is not None and _page[0] != 0


_PROGRESS = {"phase", "work"}
_ANNOUNCED = {"phase", "work", "next_phase"}


def run_slice(advance, state, *, phases, max_steps, budget_ms=None, follow_next_phase=False):
    """Combine committed steps in phases the package guarantees can repeat.

    Only plain work reports may be combined. A package can opt into continuing
    past an explicit next_phase matching the current phase. Any other report is
    delivered to the host at that boundary, including output or telemetry.
    """
    if max_steps < 1:
        raise ValueError("a cooperative slice needs at least one step")
    if max_steps == 1:
        return advance(state)

    started = perf_counter() if budget_ms is not None else None
    deadline = None if budget_ms is None else started + budget_ms * 0.001
    result = advance(state)
    phase = result.get("phase")
    if phase not in phases:
        return result
    prior_work = 0
    for _ in range(1, max_steps):
        fields = result.keys()
        if fields != _PROGRESS and not (
            follow_next_phase and fields == _ANNOUNCED and result["next_phase"] == phase
        ):
            break
        if yield_requested():
            break
        if deadline is not None:
            now = perf_counter()
            if now + (now - started) >= deadline:
                break
            started = now
        work = result["work"]
        prior_work += work["count"]
        result = advance(state)
        if result.get("phase") != phase or result["work"]["unit"] != work["unit"]:
            raise ValueError("package changed phase or work unit within a cooperative slice")
    if prior_work:
        work = result["work"]
        return dict(result, work=dict(work, count=prior_work + work["count"]))
    return result


def bind_turn(advance, *, phase, max_steps):
    """Bind a model's committed step to a bounded, interruptible worker turn."""
    if not callable(advance) or not isinstance(phase, str) or not phase:
        raise ValueError("a turn requires a committed step and a phase name")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    phases = (phase,)

    def turn(state, budget_ms=None):
        return run_slice(advance, state, phases=phases, max_steps=max_steps,
                         budget_ms=budget_ms, follow_next_phase=True)

    return turn
