"""Paired end-to-end timing for prompt blocks on a single loaded CUDA graph."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from .graph_gates import session, paired_timings


def with_rows(exchange, width):
    """Only opening requests carry the per-request prefill limit."""
    def send(message):
        if "input" in message:
            message = dict(message, input=dict(message["input"], prefill_rows=width))
        return exchange(message)
    return send


def measure(host, folder, tokens, expected):
    with ExitStack() as stack:
        exchange = session(stack, host, folder)
        modes = {rows: with_rows(exchange, rows) for rows in (1, 16)}
        ids, _, samples = paired_timings(modes, tokens)
        if ids != expected:
            raise ValueError("different reference generation")
        for sample in samples:
            sample["rows"] = sample.pop("mode")
        return samples


def compare_rows(host, folder, widths, lengths, start):
    from builders.graph.batch import inspect_decoder, sha
    from builders.graph.device import hardware
    from .graph_scores import score_trace
    from .graph_workspace import trace

    if len(set(lengths)) != len(lengths) or len(lengths) < 2 or min(lengths) < 1:
        raise ValueError("expected at least two distinct positive prompt lengths")
    batch, identity, manifest = inspect_decoder(folder, max(lengths))
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    limit = graph["prefix"]["prefill_rows"]
    vocab = graph["nodes"][-1]["shape"][1]
    if (batch != 1 or len(widths) != 2 or widths[0] == widths[1]
            or any(type(w) is not int or not 1 <= w <= limit for w in widths)
            or start < 0 or start+max(lengths) > vocab):
        raise ValueError("invalid serial prefill comparison")
    prompt = list(range(start, start+max(lengths)))
    probes = [trace(host, folder, len(prompt[:16]), prompt=prompt[:16], prefill_rows=w) for w in widths]
    for probe in probes:
        probe.pop("steps")
    if probes[0] != probes[1] or probes[0]["width"] != vocab:
        raise ValueError("prefill changed full-vocabulary logits")
    probes[0]["prompt_ids"] = prompt[:16]
    reports = {}
    with tempfile.TemporaryDirectory() as cache:
        with ExitStack() as stack:
            exchange = session(stack, host, folder, cache_dir=cache)
            modes = dict(baseline=with_rows(exchange, widths[0]), candidate=with_rows(exchange, widths[1]))
            for n in lengths:
                ids, medians, samples = paired_timings(modes, prompt[:n])
                reports[n] = dict(ids=ids, medians=medians, samples=samples, blocks=[])
        for n, report in reports.items():
            for w in widths:
                ids, scores, blocks = score_trace(host, folder, prompt[:n], 17, cache, prefill_rows=w)
                digest = hashlib.sha256(json.dumps(scores, sort_keys=True).encode()).hexdigest()
                if ids != report["ids"] or report.setdefault("top8_sha256", digest) != digest:
                    raise ValueError("prefill changed generation or scores")
                report["blocks"].append(blocks)
    if inspect_decoder(folder, max(lengths))[1] != identity:
        raise ValueError("deployment changed during replay")
    return dict(task="decoder-prefill-comparison", hardware=hardware(host), host_sha256=sha(host),
                sdk_sha256=sha(host.parent/"examples/stream_input"), token_start=start, diagnostic=probes[0],
                prefill_limit=limit, widths=widths, reports=reports, **identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path, help="CUDA worker or deployed folder with --compare-rows")
    parser.add_argument("optimizer", type=Path, nargs="?")
    parser.add_argument("--compare-rows", nargs=2, type=int, metavar=("CONTROL", "CANDIDATE"))
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--token-start", type=int, default=0)
    args = parser.parse_args()
    if args.compare_rows:
        if args.optimizer or not args.lengths:
            parser.error("--compare-rows needs a deployment, --lengths and no optimizer")
        print(json.dumps(compare_rows(args.host, args.worker, args.compare_rows, args.lengths, args.token_start),
                         indent=2, allow_nan=False))
        return
    if not args.optimizer or args.lengths or args.token_start:
        parser.error("the training fixture requires a worker and optimizer")
    import torch
    from builders.graph.check_generation import train, reference
    from builders.graph.frontends import torch_graph, onnx_graph

    torch.manual_seed(83)
    torch.set_num_threads(1)
    model = train(144, 37)
    prompt = [(1+7*i) % 37 for i in range(128)]
    with torch.no_grad():
        expected, _ = reference(model, prompt, 17)
    samples, medians = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = torch.arange(144) % 37
        torch.export.save(torch.export.export(model, (x,)), root/"lm.pt2")
        torch.onnx.export(model, (x,), root/"lm.onnx", opset_version=17, dynamo=False)
        graphs = {"torch": torch_graph(root/"lm.pt2"), "onnx": onnx_graph(root/"lm.onnx")}
        assert graphs["torch"].identity() == graphs["onnx"].identity()
        for name, graph in graphs.items():
            base, plan, folder = root/name, root/f"{name}.json", root/f"{name}-run"
            graph.package(base, args.worker)
            subprocess.run([sys.executable, "-I", args.optimizer, base, plan, "--greedy"], check=True)
            graph.package(folder, args.worker, plan=json.loads(plan.read_text()))
            samples[name] = measure(args.host, folder, prompt, expected)
            medians[name] = {rows: {k: statistics.median(s[k] for s in samples[name] if s["rows"] == rows)
                                    for k in ("first_ms", "next16_ms")} for rows in (1, 16)}
        print(json.dumps(dict(hardware=torch.cuda.get_device_name(), prompt_tokens=128,
                              generated=expected, **graphs["torch"].identity(),
                              worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest(),
                              medians_ms=medians, samples=samples), indent=2))


if __name__ == "__main__":
    main()
