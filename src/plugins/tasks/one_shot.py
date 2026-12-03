"""Adapt a package callable to one indivisible worker step per request."""


class ModelOutputError(ValueError):
    pass


def forward_result(output):
    if output is None:
        raise ModelOutputError("predict must return a JSON result")
    return {"phase": "forward", "work": {"unit": "calls", "count": 1}, "output": output}


class Invocation:
    def __init__(self, task, data):
        self.task = task
        self.data = data

    def close(self):
        self.data = None


class SingleForward:
    def __init__(self, predict):
        self.predict = predict
        self.load_report = getattr(predict, "load_report", None)
        self.warmup = getattr(predict, "warmup", None)
        self.bind_stages = getattr(predict, "bind_stages", None)
        self.plugin_warmups = getattr(predict, "plugin_warmups", {})
        self.fixed_memory_receipt = getattr(predict, "fixed_memory_receipt", None)
        self.fixed_warmup = getattr(predict, "fixed_warmup", None)
        self.resident_pool_bytes = getattr(predict, "resident_pool_bytes", None)
        self.revoke_pool = getattr(predict, "revoke_pool", None)
        self.grow_cache = getattr(predict, "grow_cache", None)
        self.trim_memory = getattr(predict, "trim_memory", None)
        self.renew_resident = getattr(predict, "renew_resident", None)
        self.resident_demand = getattr(predict, "resident_demand", None)
        self.predict_batch = getattr(predict, "predict_batch", None)

    def open(self, task, data):
        return Invocation(task, data)

    def step(self, invocation):
        return forward_result(self.predict(invocation.task, invocation.data))
