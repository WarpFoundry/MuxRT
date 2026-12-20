"""Compare native workers with identical BF16 packages, including the warm SDK path."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from builders.graph.batch import hardware, inspect, digest as json_digest
from .graph_baseline import digest, LENGTHS, run as monitor
from .graph_gates import paired_timings, session


def matched_decoder_plans(host, folders, lengths):
    from .graph_workspace import trace
    if len(set(lengths)) < 2 or len(set(lengths)) != len(lengths) or min(lengths) < 1:
        raise ValueError("need at least two distinct prompt lengths")
    plans, reservations, identities, counts = [], [], [], []
    for name in ("baseline", "candidate"):
        folder = folders[name]
        width, info = inspect(folder)
        plans.append(info.pop("graph_sha256"))
        reservations.append(info.pop("session_mib"))
        manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
        target = manifest["targets"]["cuda"]
        del target["session_mib"]["$device"]
        graph = target["worker_options"]["graph"]
        prefix = graph["prefix"]
        if (width != 1 or graph["dtype"] != "bf16" or graph["generation"] != "greedy"
                or prefix["fallback"] is not None or max(lengths)+16 > graph["nodes"][0]["shape"][0]):
            raise ValueError("expected single-session incremental BF16 decoder with sufficient capacity")
        for key in ("silu_mul", "paired_gates", "rms_rotary", "scratch_slots", "last_logits",
                    "diagnostic_rows", "prefill_rows"):
            prefix.pop(key, None)
        phases = target["execution_plan"]["tasks"]["forward"]["phases"]
        counts.append({phase: len(phases[phase].pop("nodes")) for phase in ("prefill", "decode")})
        identities.append((info, json_digest(manifest)))
    if len(plans) != 2 or identities[0] != identities[1] or plans[0] == plans[1]:
        raise ValueError("expected different physical plans for the same decoder and worker")
    count = min(16, max(lengths))
    traces = [trace(host, folder, count) for folder in folders.values()]
    for result in traces:
        result.pop("steps")  # Different prompt block sizes can split the same positions.
    if traces[0] != traces[1]:
        raise ValueError("full-vocabulary diagnostic differs across plans")
    info, logical = identities[0]
    files = {"worker": info["worker_sha256"], "weights.bin": info["weights_sha256"]}
    return dict(task="decoder-plan-comparison", logical_sha256=logical, files_sha256=files,
                plans_sha256=plans, session_mib=reservations, physical_nodes=counts,
                sdk_sha256=digest(host.parent/"examples/stream_input"), diagnostic=traces[0])


def compare(host, folders, length, rotary=False, lengths=LENGTHS, verify_scores=False, plans=False):
    for name in ("MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "CUDA_INJECTION64_PATH"):
        os.environ.pop(name, None)
    control = folders["baseline"]
    diagnostics = {}
    if plans:
        if rotary or length is not None:
            raise ValueError("use a paired length panel for plan comparison")
        diagnostics = matched_decoder_plans(host, folders, lengths)
        verify_scores = True
        identity = diagnostics.pop("files_sha256")
        workers = dict.fromkeys(folders, identity["worker"])
    else:
        files = ("worker", "weights.bin") if rotary else ("muxrt_model.json", "weights.bin")
        identity = {file: digest(control/"package"/file) for file in files}
        if any(digest(folders["candidate"]/"package"/file) != identity[file] for file in files):
            raise ValueError(f"expected identical {files}")
        workers = {name: digest(folder/"package/worker") for name, folder in folders.items()}
    if rotary:
        from .graph_workspace import trace
        manifests = {}
        for name, folder in folders.items():
            manifests[name] = manifest = json.loads((folder/"package/muxrt_model.json").read_text())
            target = manifest["targets"]["cuda"]
            target.pop("session_mib")
            phases = target["execution_plan"]["tasks"]["forward"]["phases"]
            if name == "candidate":
                pairs = target["worker_options"]["graph"]["prefix"].pop("rms_rotary")
                if not pairs:
                    raise ValueError("missing rotary pairs")
                diagnostics["pairs"] = len(pairs)
                for phase in phases.values():
                    nodes = {n["id"]: n for n in phase["nodes"]}
                    if any(src in nodes or nodes[dst]["op"] != f"rms_rotary.{dst[1:]}"
                           for dst, src in pairs.items()):
                        raise ValueError("fusion missing from execution plan")
            for phase in phases.values():
                phase.pop("nodes")
        if manifests["baseline"] != manifests["candidate"]:
            raise ValueError("unrelated graph or policy change")
        diagnostics["trace"] = trace(host, control, 19)
        if diagnostics["trace"] != trace(host, folders["candidate"], 19):
            raise ValueError("different diagnostic logits or generated IDs")
    if length is None:
        # Large prompts can have hundreds of MiB of logits. Measure the
        # production path separately from the short full-logit check.
        reports = {}
        with ExitStack() as stack:
            sessions = {name: session(stack, host, folder) for name, folder in folders.items()}
            for n in lengths:
                ids, timings, samples = paired_timings(sessions, list(range(n)))
                reports[n] = dict(ids=ids, medians=timings, samples=samples)
        if verify_scores:
            from .graph_scores import token_scores
            for n, report in reports.items():
                expected = None
                for folder in folders.values():
                    ids, scores = token_scores(host, folder, list(range(n)), 17, folder/"cache")
                    if ids != report["ids"] or (expected is not None and scores != expected):
                        raise ValueError("score trace differs from timed IDs or baseline scores")
                    expected = scores
                report["top8_sha256"] = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        return dict(files_sha256=identity, workers_sha256=workers, hardware=hardware(),
                    host_sha256=digest(host), reports=reports, **diagnostics)
    import torch
    from .graph_checkpoint import run

    prompt = list(range(length))
    case = [(prompt[:1], prompt[1:]+[0], None)]
    memory = {}
    reference = None
    for name, folder in folders.items():
        logits = run(host, folder, case, trace=True)[0]
        if reference is not None:
            torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        reference = logits
        # Sample each worker in its own process group before starting both for paired timing.
        measured = monitor(SimpleNamespace(host=host, folder=folder), "muxrt",
                           [(length, prompt)]*(2*len(LENGTHS)+4), str(folder/"cache"))
        memory[name] = {k: measured[k] for k in ("peak_mib", "warm_peak_mib")}
    with ExitStack() as stack:
        sessions = {name: session(stack, host, folder) for name, folder in folders.items()}
        generated, medians, samples = paired_timings(sessions, prompt)
    return dict(files_sha256=identity, workers_sha256=workers, prompt=prompt,
                generated=generated, aligned_logits=list(reference.shape), max_absolute_error=0,
                memory=memory, medians_ms=medians, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "baseline", "candidate"):
        parser.add_argument(key, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt-tokens", type=int, default=32)
    mode.add_argument("--panel", action="store_true",
                      help="pair SDK timings at all baseline lengths without full-logit diagnostics")
    mode.add_argument("--rms-rotary", action="store_true",
                      help="pair SDK timings across a single RMS rotary policy change")
    mode.add_argument("--compare-plans", type=int, nargs="+", metavar="LENGTH",
                      help="compare two fixed-worker plans with full and top-eight score checks")
    mode.add_argument("--lengths", type=int, nargs="+", help="paired SDK prompt lengths without diagnostics")
    parser.add_argument("--verify-scores", action="store_true", help="compare all 17 top-eight score lists after timing")
    args = parser.parse_args()
    if args.verify_scores and not (args.panel or args.lengths):
        parser.error("--verify-scores requires --panel or --lengths")
    if args.lengths and (min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths)):
        parser.error("expected distinct positive prompt lengths")
    print(json.dumps(compare(args.host, dict(baseline=args.baseline, candidate=args.candidate),
                             None if args.panel or args.rms_rotary or args.lengths or args.compare_plans else args.prompt_tokens,
                             args.rms_rotary, args.compare_plans or args.lengths or LENGTHS,
                             args.verify_scores, bool(args.compare_plans)), indent=2, allow_nan=False))
