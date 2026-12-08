"""Capture a shape-specialized unary operation on a serial CUDA worker's current device."""
import torch

def capture(operator, sample):
    with torch.inference_mode(), torch.cuda.device(sample.device):
        arg = torch.empty_like(sample)
        arg.copy_(sample)
        stream = torch.cuda.Stream(sample.device)
        stream.wait_stream(torch.cuda.current_stream(sample.device))
        with torch.cuda.stream(stream):
            result = torch.empty_like(operator(arg))
        torch.cuda.current_stream(sample.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result.copy_(operator(arg))
    def apply(value):
        arg.copy_(value)
        graph.replay()
        return result
    return apply
