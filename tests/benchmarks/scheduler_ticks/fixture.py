from time import perf_counter_ns


class Worker:
    def open(self, task, data):
        return data["steps"], []

    def step(self, state):
        limit, clock = state
        clock.append(perf_counter_ns())
        result = {"phase": "decode", "work": {"unit": "tokens", "count": 2}}
        if len(clock) == limit:
            result["output"] = clock
        return result


def load(context):
    return Worker()
