"""Whole-step graph capture per batch-width bucket, with per-operator fallback.

``StepGraphs`` holds one captured graph per admitted bucket of a ``StepGraphPlan``. A step
whose width has a bucket copies its inputs into the bucket's static ports (padding rows are
zeroed), replays the graph and returns views of the first ``width`` output rows; those views
stay valid until the next replay of the same bucket. A step wider than every bucket, or one
whose bucket failed to capture, runs ``step`` eagerly, operator by operator.

The backend does the device work. ``CudaGraphBackend`` captures with ``torch.cuda.graph``;
tests pass a backend without a device.
"""

from dataclasses import dataclass, field
from time import perf_counter

from plugin_sdk.step_graphs import Selection


@dataclass
class CapturedStep:
    bucket: object
    inputs: dict
    outputs: dict
    graph: object = None
    capture_ms: float = 0.0
    replays: int = 0
    extra: dict = field(default_factory=dict)


class CudaGraphBackend:
    """Capture a step callable on a side stream after a short warm-up."""

    def __init__(self, device, warmup=3):
        self.device, self.warmup = device, warmup

    def capture(self, step, bucket):
        import torch

        ports = bucket.port_map()
        inputs = {name: torch.zeros(p["shape"], dtype=getattr(torch, p["dtype"]),
                                    device=self.device)
                  for name, p in ports.items() if p["direction"] == "input"}
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                step(inputs)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = step(inputs)
        missing = {n for n, p in ports.items() if p["direction"] == "output"} - set(outputs)
        if missing:
            raise ValueError(f"captured step did not produce ports {sorted(missing)}")
        return CapturedStep(bucket, inputs, outputs, graph)

    def load(self, entry, inputs, width):
        for name, static in entry.inputs.items():
            static[:width].copy_(inputs[name])
            if width < len(static):
                static[width:].zero_()

    def replay(self, entry):
        entry.graph.replay()

    def view(self, entry, width):
        return {name: out[:width] for name, out in entry.outputs.items()}

    def reset(self, entry):
        entry.graph.reset()


class StepGraphs:
    """Replay a captured step for widths with a bucket; run ``step`` eagerly otherwise."""

    def __init__(self, plan, step, backend):
        self.plan, self.step, self.backend = plan, step, backend
        self.entries = {}
        self.capture_ms = 0.0

    def capture(self):
        for bucket in list(self.plan.admitted):
            began = perf_counter()
            try:
                entry = self.backend.capture(self.step, bucket)
            except Exception as error:  # a bucket that cannot capture falls back, the step does not fail
                self.plan.disable(bucket.width, f"capture_failed: {type(error).__name__}")
                continue
            entry.capture_ms = (perf_counter() - began) * 1000
            self.capture_ms += entry.capture_ms
            self.entries[bucket.width] = entry
        return self

    def run(self, inputs, width):
        selection = self.plan.select(width)
        if selection.hit and selection.bucket.width not in self.entries:
            selection = Selection(width, reason="not_captured")
        self.plan.record(selection)
        if not selection.hit:
            return self.step(inputs)
        entry = self.entries[selection.bucket.width]
        self.backend.load(entry, inputs, width)
        self.backend.replay(entry)
        entry.replays += 1
        return self.backend.view(entry, width)

    def release(self):
        for entry in self.entries.values():
            self.backend.reset(entry)
        self.entries.clear()
        self.plan.release()

    def receipt(self):
        receipt = self.plan.receipt()
        receipt["capture_ms"] = round(self.capture_ms, 3)
        receipt["replays"] = {str(w): e.replays for w, e in sorted(self.entries.items())}
        return receipt
