"""Replay matched BF16 graph packages on warm hosts with mixed prompt lengths."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(folder):
    package = folder/"package"
    desc = json.loads((package/"muxrt_model.json").read_bytes())
    target = desc["targets"]["cuda"]
    width = target.pop("max_sessions")
    if width > 1:
        if target.pop("open_batch") != ["forward"] or target.pop("step_batch") != {"forward": width}:
            raise ValueError("inconsistent batch policy")
    if json.loads((folder/"deploy.json").read_bytes()) != dict(
            models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("expected local graph deployment")
    return width, dict(graph_sha256=digest(desc), worker_sha256=sha(package/"worker"),
                       weights_sha256=sha(package/"weights.bin"),
                       session_mib=target["session_mib"]["$device"])


def jobs(lengths, count, trace=False):
    return b"".join((json.dumps(dict(model="graph", task="forward", trace=trace, id=str(i),
        input=dict(token_ids=list(range(20+i, 20+i+n)), max_new_tokens=count,
                   trace_logits=trace)))+"\n").encode() for i, n in enumerate(lengths))


def outputs(rows, size, count):
    ids = {r["id"]: r["ok"]["token_ids"] for r in rows}
    if (len(rows) != size or sorted(map(int, ids)) != list(range(size))
            or any(len(tokens) != count for tokens in ids.values())):
        raise ValueError("missing or incomplete request")
    return digest(ids)


def diagnostic(cmd, env):
    lengths = [3, 4, 1, 7, 8, 8, 6, 5]
    wire = jobs(lengths, 3, True)
    data = subprocess.check_output(cmd, input=wire, timeout=60,
                                   env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"))
    rows = list(map(json.loads, data.splitlines()))
    logits, shared = {}, {"prefill": 0, "decode": 0}
    for row in rows:
        scores = []
        for step in row["trace"]:
            for op in step["resources"]["operators"]:
                if "logits" in op:
                    if op["position"] != len(scores) or not op["logits"]:
                        raise ValueError("invalid logit trace")
                    scores.append(digest(op["logits"]))
                if op.get("projection_requests", 1) > 1:
                    key = step["phase"]
                    shared[key] = max(shared[key], op["projection_requests"])
        if len(scores) != lengths[int(row["id"])]+2:
            raise ValueError("incomplete logit trace")
        logits[row["id"]] = scores
    requests = list(map(json.loads, jobs(lengths, 3).splitlines()))
    requests[2]["input"]["token_ids"] = [9999999]
    bad = "".join(json.dumps(r)+"\n" for r in requests).encode()
    replies = subprocess.check_output(cmd, input=bad, timeout=60, env=env)
    peers = {r["id"]: r for r in map(json.loads, replies.splitlines())}
    if (len(peers) != len(lengths) or peers["2"].get("error") != "token out of vocabulary"
            or any(peers[r["id"]].get("ok") != r["ok"] for r in rows if r["id"] != "2")):
        raise ValueError("failed request affected peers")
    return digest([outputs(rows, len(lengths), 3), logits]), shared


@contextmanager
def warm(cmd, env):
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            def exchange(wire, size, count):
                start = time.perf_counter_ns()
                proc.stdin.write(wire)
                proc.stdin.flush()
                lines = [proc.stdout.readline() for _ in range(size)]
                elapsed = (time.perf_counter_ns()-start)/1e6
                return outputs(list(map(json.loads, lines)), size, count), elapsed
            yield exchange
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    env = dict(os.environ, MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    widths, metadata = zip(*(inspect(f) for f in args.folders))
    if (len(widths) < 2 or widths[0] != 1 or len(set(widths)) != len(widths)
            or any(m != metadata[0] for m in metadata)):
        parser.error("provide matching packages starting at width 1")
    hardware, = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                         "--format=csv,noheader"], text=True).splitlines()
    commands = [[args.host, "run", f/"deploy.json"] for f in args.folders]
    checks = [diagnostic(cmd, env) for cmd in commands]
    if (len(set(h for h, _ in checks)) != 1 or any(min(d.values()) < 2 for _, d in checks[1:])):
        raise ValueError(f"logit mismatch or missing grouped calls {checks}")
    trials = []
    with ExitStack() as stack:
        hosts = [stack.enter_context(warm(cmd, env)) for cmd in commands]
        for lengths, count in [([3, 4, 1, 7, 11, 4, 5, 6], 16), ([8, 9, 16, 17, 2, 5, 6, 1], 8)]:
            wire = jobs(lengths, count)
            samples = [[] for _ in hosts]
            orders, hashes = [], set()
            for i in range(-2, 10):
                order = [(i+j) % len(hosts) for j in range(len(hosts))]
                for j in order:
                    result, ms = hosts[j](wire, len(lengths), count)
                    hashes.add(result)
                    if len(hashes) != 1:
                        raise ValueError("generated token mismatch")
                    if i >= 0:
                        samples[j].append(round(ms, 4))
                if i >= 0:
                    orders.append(order)
            trials.append(dict(prompt_lengths=lengths, generated=count, output_sha256=hashes.pop(),
                               orders=orders, burst_ms=samples))
    print(json.dumps(dict(**metadata[0], host_sha256=sha(args.host), hardware=hardware,
                          widths=widths, diagnostic_sha256=checks[0][0],
                          shared_requests=[d for _, d in checks], trials=trials), indent=2))


if __name__ == "__main__":
    main()
