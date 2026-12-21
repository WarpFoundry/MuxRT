"""Compare cumulative and incremental delivery on one live greedy session."""
import argparse
import json
from pathlib import Path
from statistics import median

from builders.graph.batch import digest, sha
from builders.graph.wire import channel, read_line


def exchange(proc, message):
    proc.stdin.write((json.dumps(message)+"\n").encode())
    proc.stdin.flush()
    line, stamp = read_line(proc)
    return json.loads(line), stamp, len(line)+1


def sample(proc, prompt, expected, delta):
    request = dict(token_ids=prompt, max_new_tokens=1, more_generation=True)
    if delta:
        request["stream_delta"] = True
    job = dict(id="live", model="graph", task="forward", input=request)
    messages = [job] + [dict(sequence=i-1, end=i+1 == len(expected), data=dict(max_new_tokens=1))
                        for i in range(1, len(expected))]
    packets = [(json.dumps(m)+"\n").encode() for m in messages]
    lines = []
    for packet in packets:
        proc.stdin.write(packet)
        proc.stdin.flush()
        lines.append(read_line(proc))
    # Decode and verify outside the measured delivery interval.
    total = sum(len(line)+1 for line, _ in lines)
    for index, (token, (line, _)) in enumerate(zip(expected, lines, strict=True)):
        reply = json.loads(line)
        final = index+1 == len(expected)
        ids = [token] if delta else expected[:index+1]
        wanted = dict(ok=dict(token_ids=ids)) if final else dict(
            partial=dict(token_ids=ids, position=len(prompt)+index))
        if reply != wanted:
            raise ValueError(f"unexpected reply at token {index} in delta={delta}")
    return dict(delta=delta, reply_bytes=total, continuation_ns=lines[-1][1]-lines[0][1])


def compare(host, package, prompt, count, rounds):
    if count < 2 or rounds < 1 or not prompt:
        raise ValueError("expected prompt, at least two tokens and positive rounds")
    with channel([host, "stream", package/"deploy.json", "--reuse"]) as proc:
        result, _, _ = exchange(proc, dict(id="control", model="graph", task="forward",
                                          input=dict(token_ids=prompt, max_new_tokens=count)))
        expected = result["ok"]["token_ids"]
        if len(expected) != count or any(type(t) is not int or t < 0 for t in expected):
            raise ValueError("invalid uninterrupted control")
        for flag in (False, True):
            sample(proc, prompt, expected, flag)
        runs = [sample(proc, prompt, expected, flag)
                for _ in range(rounds) for flag in (False, True, True, False)]
    return dict(host_sha256=sha(host), manifest_sha256=sha(package/"package/muxrt_model.json"),
                worker_sha256=sha(package/"package/worker"), weights_sha256=sha(package/"package/weights.bin"),
                prompt=prompt, count=count, tokens_sha256=digest(expected), runs=runs,
                median_ns_per_token={mode: median(r["continuation_ns"] for r in runs if r["delta"] == flag)/(count-1)
                                     for flag, mode in enumerate(("cumulative", "delta"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 8, 15])
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=2)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
