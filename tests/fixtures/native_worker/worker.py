"""A Python worker that serves one task by calling a native tvm-ffi stage provider.

`apply` adds a constant through the native library. `crash` calls an export that segfaults, and
`reject` one that raises. The worker never imports the library itself: it receives the handle
from the platform's stage loader, the same way every other stage provider arrives.
"""
import numpy

from runtime.forward import SingleForward
from runtime.release_modules import stage_loader
from runtime.task_worker import serve


def load(plan, slots):
    ops = slots["ops"]

    def bind(selected):
        return selected

    def predict(task, value):
        x = numpy.array([value], dtype=numpy.float32)
        y = numpy.zeros(1, dtype=numpy.float32)
        if task == "crash":
            ops["boom"](0)
        elif task == "reject":
            ops["reject"](0)
        else:
            ops["scale"](x, y, 2.0)
        return float(y[0])

    runner = SingleForward(None)
    runner.predict = predict
    runner.bind_stages = bind
    return runner


serve(stage_loader(load))
