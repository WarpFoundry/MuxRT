"""Replay Hyperflare prompts through a trusted MuxRT ABI 1 diagnostic package."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

from .hyperflare_baseline import LENGTHS, NEW, identity, panel


def validate(reference, source, plan):
    hashes = identity(source)
    if hashes != reference["local_source_sha256"]:
        raise ValueError("reference checkpoint differs")
    files = plan["release"]
    for name, digest in hashes.items():
        item = files["checkpoint/" + name]
        if name == "config.json":
            if json.loads(Path(item["source"]).read_bytes()) != json.loads((source/name).read_bytes()):
                raise ValueError("different model configuration")
        elif item["sha256"] != digest:
            raise ValueError(f"different checkpoint file {name}")
    if "rsi-generate" not in plan["tasks"] or plan["max_sessions"] != 1:
        raise ValueError("expected one ABI generation session")
    opts = reference["options"]
    if (reference["protocol"] != "loopback-completion-sse-logprobs0-v1"
            or opts["max_tokens"] != NEW or opts["temperature"] != 0 or opts["ignore_eos"] is not True):
        raise ValueError("incompatible sampling")
    vocab, prompts = panel(source, reference["seed"])
    for i, (row, prompt) in enumerate(zip(reference["samples"], prompts, strict=True)):
        if row["prompt"] != prompt or row["warmup"] is not (i < 2*len(LENGTHS)):
            raise ValueError("different prompt or warmup")
        if len(row["ids"]) != NEW or any(type(t) is not int or not 0 <= t < vocab for t in row["ids"]):
            raise ValueError("invalid reference output")
    return vocab


def replay(host, catalog, plan, samples):
    rows = []
    with subprocess.Popen([host, "run", catalog], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        try:
            for i, sample in enumerate(samples):
                request = dict(id=str(i), model=plan["model"], task="rsi-generate",
                               input=dict(input_ids=[sample["prompt"]], output_tokens=NEW))
                start = perf_counter_ns()
                print(json.dumps(request), file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                elapsed = perf_counter_ns()-start
                reply = json.loads(line)
                if "ok" not in reply or reply["plan"] != plan["id"]:
                    raise ValueError(f"unexpected reply {reply}")
                rows.append(dict(reply=reply, elapsed_ns=elapsed))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("MuxRT failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    return rows


def summarize(samples, rows, vocab):
    groups = {n: [] for n in LENGTHS}
    for i, (sample, row) in enumerate(zip(samples, rows, strict=True)):
        reply = row["reply"]
        result = reply["ok"]
        ids, = result["token_ids"]
        n = len(sample["prompt"])
        if (reply["id"] != str(i) or result["cached_input_tokens"] != [0]
                or result["input_tokens"] != [n] or result["output_tokens"] != [NEW]
                or len(ids) != NEW or any(type(t) is not int or not 0 <= t < vocab for t in ids)
                or any(not math.isfinite(t) or t <= 0 for t in
                       (result["prefill_s"], result["decode_s"], row["elapsed_ns"]))):
            raise ValueError("invalid generation or workload mismatch")
        if not sample["warmup"]:
            groups[n].append(dict(worker_prefill_ms=result["prefill_s"]*1000,
                                  worker_decode15_ms=result["decode_s"]*1000,
                                  client_total_ms=row["elapsed_ns"]/1e6,
                                  first_equal=ids[0] == sample["ids"][0], all_equal=ids == sample["ids"]))
    if any(len(group) != 8 for group in groups.values()):
        raise ValueError("incomplete measurement")
    return {n: {k: (sum if k.endswith("_equal") else median)(x[k] for x in group)
                for k in group[0]} for n, group in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "catalog", "source", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plan, = json.loads(args.catalog.read_bytes())["plans"]
    data = args.reference.read_bytes()
    ref = json.loads(data)
    vocab = validate(ref, args.source, plan)
    rows = replay(args.host, args.catalog, plan, ref["samples"])
    print(json.dumps(dict(protocol="muxrt-abi1-serial-v1", reference_sha256=hashlib.sha256(data).hexdigest(),
                          summary=summarize(ref["samples"], rows, vocab), samples=rows), allow_nan=False))
