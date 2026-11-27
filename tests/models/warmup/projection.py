"""External model fixture that needs its captured CUDA graph before taking requests."""

import json
import torch


class Projection:
    def __init__(self, context):
        weights = json.loads((context["root"] / "weights.json").read_text())
        self.weight = torch.tensor(weights, device="cuda", dtype=torch.float32)
        self.domain = context["device"]
        self.load_report = {"weight_shape": list(self.weight.shape)}
        self.graph = None
        self.replays = 0

    def resident_pool_bytes(self):
        # The package owns the input and output buffers; report only their known storage.
        size = (
            0
            if self.graph is None
            else sum(t.untyped_storage().nbytes() for t in (self.input, self.output))
        )
        return {self.domain: {"quota": 1048576, "allocated": size}}

    def warmup(self, config):
        if self.graph is not None:
            raise ValueError("duplicate warmup")
        self.input = torch.zeros(config["width"], device=self.weight.device)
        self.output = torch.empty(self.weight.shape[0], device=self.weight.device)
        torch.mv(self.weight, self.input, out=self.output)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            torch.mv(self.weight, self.input, out=self.output)
        self.graph.replay()
        torch.cuda.synchronize()
        return {"width": config["width"], "device": str(self.weight.device)}

    def __call__(self, task, data):
        if self.graph is None:
            raise ValueError("graph was never prepared")
        if len(data) != self.input.numel():
            raise ValueError("input width mismatch")
        self.input.copy_(self.input.new_tensor(data))
        self.graph.replay()
        self.replays += 1
        return {"projection": self.output.tolist(), "replays": self.replays}


class Stepped(Projection):
    def open(self, task, data):
        return data

    def step(self, data):
        return {"phase": "project", "output": self("project", data)}


def build(context):
    model = Stepped if context["plan"]["profile"] == "stepped" else Projection
    return model(context)
