"""Instance-local CUDA graphs for the resident vocabulary projection."""

from time import perf_counter
import torch


class ProjectionGraphs:
    def __init__(self, buckets):
        self.buckets = tuple(sorted(set(buckets)))
        if not self.buckets or min(self.buckets) < 1:
            raise ValueError("graph buckets must be positive")
        self.entries = {}
        self.replays = 0
        self.capture_ms = 0.0

    def pinned_weight_storages(self):
        return {(str(weight.device), weight.untyped_storage().data_ptr())
                for weight, _, _, _ in self.entries.values()}

    def project(self, hidden, weight):
        matrix = hidden.reshape(-1, hidden.shape[-1])
        bucket = next((n for n in self.buckets if n >= len(matrix)), None)
        if bucket is None:
            return torch.nn.functional.linear(hidden, weight)
        key = (weight.device, weight.data_ptr(), weight.dtype, bucket)
        if key not in self.entries:
            began = perf_counter()
            static = weight.new_zeros((bucket, weight.shape[1]))
            stream = torch.cuda.Stream(device=weight.device)
            stream.wait_stream(torch.cuda.current_stream(weight.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    torch.nn.functional.linear(static, weight)
            torch.cuda.current_stream(weight.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = torch.nn.functional.linear(static, weight)
            self.capture_ms += (perf_counter() - began) * 1000
            self.entries[key] = (weight, static, out, graph)
        _, static, out, graph = self.entries[key]
        static[: len(matrix)].copy_(matrix)
        graph.replay()
        self.replays += 1
        # The caller owns the result across future replays.
        return out[: len(matrix)].clone().reshape(*hidden.shape[:-1], weight.shape[0])
