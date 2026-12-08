"""Group up to four committed text tokens at the Thinker decode boundary."""

from runtime.cooperation import run_slice


def bind(single_step, *, phase="decode", max_steps=4):
    def step(state, budget_ms=None):
        return run_slice(single_step, state, phases=(phase,), max_steps=max_steps,
                         budget_ms=budget_ms, follow_next_phase=True)

    return step
