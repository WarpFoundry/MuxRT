"""Measure a package's short encoder through host consumption and audit captured copies."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns

from .embedding_row_sessions import load_backend
from tests.integration.four_gpu_tasks import EVIDENCE


def run(package, repeats):
    backend, slots, options = load_backend(package)
    model = backend.model
    torch = backend.torch
    width, length = options["graph_shape"]
    texts = json.loads((EVIDENCE / "reference.json").read_bytes())["embedding"]["text"]
    cases = [texts, [texts[-1]], list(reversed(texts))]
    inputs = [model.prepare_inputs(row) for row in cases]
    assert all(ids.shape[0] <= width and ids.shape[1] <= length for ids, _, _ in inputs)
    records = [[] for _ in cases]
    destination = None
    max_error = 0
    with torch.inference_mode():
        expected = [model.encode_tensors(*(t.to("cuda") for t in tensors)).cpu() for tensors in inputs]
        before = Counter(model.transfers.report()["bytes_by_role"])
        for iteration in range(-8, repeats):
            for index, tensors in enumerate(inputs):
                start = perf_counter_ns()
                result = model.encode_inputs(*tensors)
                values = result.tolist()
                elapsed_us = (perf_counter_ns() - start) / 1000
                if iteration >= 0:
                    records[index].append(elapsed_us)
                destination = result.device.type
                if "capture" in slots["encode"]:
                    assert destination == "cpu" and result.is_pinned()
                else:
                    assert destination == "cuda"
                actual = torch.tensor(values, dtype=expected[index].dtype)
                assert actual.shape == expected[index].shape
                error = (actual - expected[index]).abs().max().item()
                assert error <= 1e-5, (index, error)
                max_error = max(error, max_error)
        delta = Counter(model.transfers.report()["bytes_by_role"]) - before
        replays = (repeats + 8) * len(inputs)
        assert delta["encoded_input"] == replays * width * length * 3 * inputs[0][0].element_size()
        output_bytes = width * result.shape[1] * result.element_size()
        assert delta["encoded_output"] == (replays * output_bytes if destination == "cpu" else 0)
        # An oversized, single row must use the original model forward.
        fallback = model.prepare_inputs(["中" * length])
        assert fallback[0].shape[1] > length
        before = Counter(model.transfers.report()["bytes_by_role"])
        result = model.encode_inputs(*fallback)
        torch.cuda.synchronize()
        eager = model.encode_tensors(*(t.to("cuda") for t in fallback))
        assert torch.equal(result, eager) and result.device.type == "cuda"
        fallback_delta = Counter(model.transfers.report()["bytes_by_role"]) - before
        assert fallback_delta["encoded_output"] == 0
    return dict(bindings=slots, destination=destination, max_abs_error=max_error, replays=replays,
                graph_shape=[width, length], completed_transfer_bytes=delta, fallback_bytes=fallback_delta,
                rows=[len(x) for x in cases], host_ready_us=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.package.resolve(), args.repeats)) + "\n")
