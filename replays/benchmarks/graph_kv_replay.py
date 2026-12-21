"""Check native decode against fresh prefill on every frozen greedy history."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from builders.graph.wire import channel, receive
from .graph_release import stream
from .graph_baseline import LENGTHS, NEW, check_package, digest, panel


def histories(source, report):
    cases = panel(source, report["seed"])
    if (hashlib.sha256(json.dumps(cases).encode()).hexdigest() != report["prompts_sha256"]
            or report["generated"] != NEW):
        raise ValueError("different prompts or generation budget")
    first, _, _, last = report["runs"]
    if first["engine"] != "muxrt" or last["engine"] != "muxrt":
        raise ValueError("missing native ABBA runs")
    start = 2*len(LENGTHS)
    for i, ((n, prompt), a, b) in enumerate(zip(cases[start:], first["samples"],
                                                last["samples"], strict=True), start):
        if (any((s["case"], s["length"]) != (i, n) for s in (a, b))
                or a["ids"] != b["ids"] or len(a["ids"]) != NEW
                or any(type(t) is not int or t < 0 for t in a["ids"])):
            raise ValueError("unstable or misaligned native history")
        yield i, prompt, a["ids"]


def query(proc, prompt, count, width, *, split_last=False):
    job = dict(id="kv", model="graph", task="forward", trace=True,
               input=dict(token_ids=prompt, max_new_tokens=count, trace_top_scores=True))
    if width is not None:
        job["input"]["prefill_rows"] = width
    if split_last:
        if len(prompt) < 2:
            raise ValueError("need a prefix before the final token")
        job["input"].update(token_ids=prompt[:-1], more_prompt=True)
        proc.stdin.write((json.dumps(job)+"\n").encode())
        proc.stdin.flush()
        partial, _ = receive(proc)
        if partial != dict(partial=dict(accepted_tokens=len(prompt)-1)):
            raise ValueError("wrong prompt boundary")
        job = dict(sequence=0, end=True, data=dict(token_ids=prompt[-1:]))
    proc.stdin.write((json.dumps(job)+"\n").encode())
    proc.stdin.flush()
    result, _ = receive(proc)
    ids = result["ok"]["token_ids"]
    records = [(step["phase"], op) for step in result["trace"]
               for op in step["resources"]["operators"]
               if "top_scores" in op and op["position"] >= len(prompt)-1]
    if len(records) != count or len(ids) != count:
        raise ValueError("incomplete score trace")
    for i, ((phase, op), token) in enumerate(zip(records, ids)):
        scores = op["top_scores"]
        if (phase != ("decode" if i else "prefill") or op["position"] != len(prompt)-1+i
                or len(scores) != 8 or len(dict(scores)) != 8 or scores[0][0] != token
                or any(type(t) is not int or t < 0 or not math.isfinite(s) for t, s in scores)
                or scores != sorted(scores, key=lambda pair: (-pair[1], pair[0]))):
            raise ValueError("invalid greedy score trace")
    return [op["top_scores"] for _, op in records]


def compare(run, prompt, ids, limit):
    cached = run(prompt, len(ids), None)
    if [row[0][0] for row in cached] != ids:
        raise ValueError("cached execution does not reproduce frozen IDs")
    widths = dict(default=None)
    if len(prompt) < limit:
        widths["prompt_boundary"] = len(prompt)
    result = {}
    for name, width in widths.items():
        different, changed = [], []
        for step, scores in enumerate(cached):
            # Always force the original history, even after a different winner.
            fresh, = run(prompt+ids[:step], 1, width)
            if fresh != scores:
                different.append(step)
            if fresh[0][0] != ids[step]:
                changed.append(dict(step=step, cached=scores, fresh=fresh))
        result[name] = dict(top8_differences=different, winner_changes=changed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "source", "audit", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    raw = args.reference.read_bytes()
    report = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    identity = check_package(args.source, args.folder, json.loads(args.audit.read_bytes()),
                             capacity=report["capacity"], profiled=True)
    original = report["identity"]
    if dict(original, worker_sha256=identity["worker_sha256"]) != identity:
        raise ValueError("different graph deployment")
    cases = list(histories(args.source, report))
    results = []
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, MUXRT_CACHE=cache, MUXRT_MEASURE_WORKER_STEPS="bindings")
        for key in ("MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "MUXRT_CPU_PLACEMENT",
                    "CUDA_INJECTION64_PATH"):
            env.pop(key, None)
        # Run the installed release check without worker tracing as well.
        plain = dict(env)
        plain.pop("MUXRT_MEASURE_WORKER_STEPS")
        for _, prompt, ids in cases:
            stream(args.host.resolve(), (args.folder/"deploy.json").resolve(), plain, prompt, ids)
        with channel([args.host, "stream", args.folder/"deploy.json", "--reuse"], env=env) as proc:
            def run(*args):
                return query(proc, *args)
            for i, prompt, ids in cases:
                row = compare(run, prompt, ids, identity["prefill_rows"])
                results.append(dict(case=i, length=len(prompt), comparisons=row))
    print(json.dumps(dict(identity=identity, release_stream_checked=True, host_sha256=digest(args.host), generated=NEW,
                          reference_sha256=hashlib.sha256(raw).hexdigest(), cases=results),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
