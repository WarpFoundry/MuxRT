"""Group up to four committed text tokens at the Thinker decode boundary."""

from runtime.cooperation import run_slice


def bind(single_step):
    def step(state, budget_ms=None):
        return run_slice(single_step, state, phases=("decode",), max_steps=4,
                         budget_ms=budget_ms, follow_next_phase=True)

    return step
