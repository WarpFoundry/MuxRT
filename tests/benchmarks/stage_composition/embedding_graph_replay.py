"""Measure a package's short encoder through host consumption and audit captured copies."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns

from .embedding_row_sessions import load_backend
from tests.integration.four_gpu_tasks import EVIDENCE


def run(package, repeats, *, exact_shapes=False):
    backend, slots, options = load_backend(package)
    model = backend.model
    torch = backend.torch
    width, length = options["graph_shape"]
    texts = json.loads((EVIDENCE / "reference.json").read_bytes())["embedding"]["text"]
    shapes = [options["graph_shape"], *options.get("extra_graph_shapes", [])]
    cases = [texts, [texts[-1]], list(reversed(texts))]
    for rows, tokens in options.get("extra_graph_shapes", []):
        cases.append(["中" * (tokens - 2)] * rows)
    inputs = [model.prepare_inputs(row) for row in cases]
    # Derive the expected transfer size from each input independently of the release.
    captures = [min((s for s in shapes if s[0] >= ids.shape[0] and s[1] >= ids.shape[1]),
                    key=lambda s: (s[0] * s[1], *s)) for ids, _, _ in inputs]
    if exact_shapes:
        for i, (ids, _, _) in enumerate(inputs):
            if ids.shape[0] <= width and ids.shape[1] <= length:
                captures[i] = [width, length]
            else:
                assert list(ids.shape) in shapes
                captures[i] = list(ids.shape)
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
        expected_input = sum(r * n for r, n in captures) * 3 * inputs[0][0].element_size()
        assert delta["encoded_input"] == (repeats + 8) * expected_input
        expected_output = sum(s[0] for s in captures) * result.shape[1] * result.element_size()
        assert delta["encoded_output"] == ((repeats + 8) * expected_output if destination == "cpu" else 0)
        # Find an uncovered legal input. A graph may cover the complete single-request envelope.
        longest = max(s[1] for s in shapes)
        fallback_texts = (["中" * (longest - 1)] if longest < model.limit
                          else ["中" * (model.limit - 2)] * 8)
        fallback = model.prepare_inputs(fallback_texts)
        fallback_delta = None
        if exact_shapes and longest > length + 1:
            # This fits a larger capture but must still use eager under the exact policy.
            fallback = model.prepare_inputs(["中" * (length - 1)])
        dims = list(fallback[0].shape)
        covered = (dims[0] <= width and dims[1] <= length or dims in shapes) if exact_shapes else any(
            dims[0] <= r and dims[1] <= n for r, n in shapes)
        if not covered:
            before = Counter(model.transfers.report()["bytes_by_role"])
            result = model.encode_inputs(*fallback)
            torch.cuda.synchronize()
            eager = model.encode_tensors(*(t.to("cuda") for t in fallback))
            assert torch.equal(result, eager) and result.device.type == "cuda"
            fallback_delta = Counter(model.transfers.report()["bytes_by_role"]) - before
            assert fallback_delta["encoded_output"] == 0
    return dict(bindings=slots, destination=destination, max_abs_error=max_error, replays=replays,
                graph_shape=[width, length], selected_shapes=captures, completed_transfer_bytes=delta, fallback_bytes=fallback_delta,
                rows=[len(x) for x in cases], host_ready_us=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--exact-shapes", action="store_true", help="expect the base envelope and exact additional shapes")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.package.resolve(), args.repeats, exact_shapes=args.exact_shapes)) + "\n")
