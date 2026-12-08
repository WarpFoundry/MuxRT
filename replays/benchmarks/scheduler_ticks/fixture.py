from time import perf_counter_ns
from types import MethodType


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


# Both configurations execute this exact function on the active worker.
advance = Worker.step


def load(context):
    worker = Worker()
    if providers := context.get("stage_providers"):
        def bind(selected):
            worker.step = MethodType(providers["decode"]["advance"], worker)
            return selected
        worker.bind_stages = bind
    return worker
