"""Measure resumed prompt blocks with and without a coalescing limit."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

from builders.graph.batch import decoder_identity, sha
from builders.graph.wire import channel, receive


def send(proc, request):
    packet = (json.dumps(request)+"\n").encode()
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    result, finish = receive(proc)
    return result, finish-start


def run(proc, prompt, split, trace=False, budget=1):
    setup = dict(id="resume", model="graph", task="forward", trace=trace,
                 input=dict(token_ids=prompt[:split], max_new_tokens=budget, more_prompt=True))
    first, _ = send(proc, setup)
    if first["partial"] != dict(accepted_tokens=split):
        raise ValueError("unexpected accepted prefix")
    reply, elapsed = send(proc, dict(sequence=0, end=True, data=dict(token_ids=prompt[split:])))
    ids = reply["ok"]["token_ids"]
    if len(ids) != budget:
        raise ValueError("incomplete generation")
    widths = [step["resources"]["operators"][0]["rows"] for step in reply.get("trace", [])
              if step["phase"] == "prefill"]
    return ids, widths, elapsed


def compare(host, base, candidate, root):
    before, after = [decoder_identity(folder, 512) for folder in (base, candidate)]
    manifests = [json.loads((folder/"package/muxrt_model.json").read_bytes()) for folder in (base, candidate)]
    limit = manifests[1]["targets"]["cuda"]["worker_options"]["graph"]["prefix"].pop("coalesce_rows")
    if (manifests[0] != manifests[1] or any(before[k] != after[k] for k in
            ("worker_sha256", "weights_sha256", "direct_stream", "session_mib"))):
        raise ValueError("only the prompt coalescing limit may differ")
    rows = [dict(length=n, split=s) for n, s in [(32, 11), (128, 16), (128, 17), (512, 31)]]
    for trace in (True, False):
        env = os.environ.copy()
        env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
        if trace:
            env["MUXRT_MEASURE_WORKER_STEPS"] = "bindings"
        with ExitStack() as stack:
            procs = [stack.enter_context(channel([host, "stream", folder/"deploy.json", "--reuse"],
                                                 env=dict(env, MUXRT_CACHE=str(root/str(i)))))
                     for i, folder in enumerate((base, candidate))]
            for row in rows:
                prompt = list(range(1, row["length"]+1))
                split = row["split"]
                if trace:
                    a, b = [run(proc, prompt, split, True, 16) for proc in procs]
                    if a[0] != b[0] or any(sum(x[1]) != len(prompt) for x in (a, b)):
                        raise ValueError((row, a, b))
                    tail = len(prompt)-split
                    page = 16-split%16
                    old = [split, page, tail-page] if split%16 and tail>page else [split, tail]
                    expected = [split, tail] if tail<=limit else old
                    if a[1] != old or b[1] != expected:
                        raise ValueError((row, a[1], b[1], old, expected))
                    row.update(ids=a[0], blocks=[a[1], b[1]])
                    continue
                samples = [[], []]
                for proc in procs:
                    if run(proc, prompt, split, budget=16)[0] != row["ids"]:
                        raise ValueError("different direct output")
                for trial in range(-3, 24):
                    for index in (trial % 2, 1-trial % 2):
                        ids, _, elapsed = run(procs[index], prompt, split)
                        if ids != row["ids"][:1]:
                            raise ValueError("different first token")
                        if trial >= 0:
                            samples[index].append(elapsed)
                row.update(resume_ns=samples, speedup=median(samples[0])/median(samples[1]))
    return dict(coalesce_rows=limit, host_sha256=sha(host), control=before, candidate=after, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("host", "base", "candidate"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(args.host, args.base, args.candidate, Path(tmp)), indent=2))
