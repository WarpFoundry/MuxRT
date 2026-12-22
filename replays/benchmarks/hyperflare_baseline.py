"""Independent loopback SSE probe. Timing includes logprob formatting and HTTP."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter_ns

LENGTHS = (16, 128, 512)
NEW = 16


def panel(source, seed):
    config = json.loads((source / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    tokenizer = json.loads((source / "tokenizer.json").read_text())
    base = tokenizer["model"]["vocab"]
    special = {item["id"] for item in tokenizer["added_tokens"] if item["special"]}
    pool = sorted(i for i in base.values() if 3 <= i < vocab and i not in special)
    rng = random.Random(seed)
    return vocab, [[rng.choice(pool) for _ in range(n)] for _ in range(10) for n in LENGTHS]


def observe(lines, start, size, vocab):
    ids, marks = [], []
    done = finished = False
    usage = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        now = perf_counter_ns()
        if not line.startswith(b"data:"):
            raise ValueError("unexpected SSE field")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if "error" in event or usage is not None:
            raise ValueError(f"unexpected event {event}")
        if event.get("usage") is not None:
            usage = event["usage"]
        if not event["choices"]:
            continue
        choice, = event["choices"]
        if choice["index"] != 0 or finished:
            raise ValueError("unexpected choice")
        tokens = (choice.get("logprobs") or {}).get("tokens", [])
        if len(tokens) > 1:
            raise ValueError("coalesced IDs cannot establish individual arrival times")
        if tokens:
            match = re.fullmatch(r"token_id:([0-9]+)", tokens[0])
            if not match or int(match[1]) >= vocab:
                raise ValueError("invalid token ID")
            ids.append(int(match[1]))
            marks.append(now - start)
        if choice["finish_reason"] is not None:
            if choice["finish_reason"] != "length":
                raise ValueError("unexpected termination")
            finished = True
    if not (done and finished and len(ids) == NEW and usage and
            usage["prompt_tokens"] == size and usage["completion_tokens"] == NEW):
        raise ValueError("incomplete generation or workload mismatch")
    return {"ids": ids, "arrival_ns": marks}


def run(client, model, vocab, cases):
    options = dict(model=model, stream=True, stream_options={"include_usage": True},
                   max_tokens=NEW, temperature=0, ignore_eos=True, logprobs=0,
                   return_tokens_as_token_ids=True)
    rows = []
    for index, prompt in enumerate(cases):
        payload = json.dumps(dict(options, prompt=prompt))
        start = perf_counter_ns()
        client.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        with client.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(response.read(2048))
            result = observe(response, start, len(prompt), vocab)
            response.read()
        rows.append(dict(result, prompt=prompt, warmup=index < 2 * len(LENGTHS)))
    stats = {}
    for n in LENGTHS:
        times = [r["arrival_ns"] for r in rows if not r["warmup"] and len(r["prompt"]) == n]
        if len(times) != 8:
            raise ValueError("unexpected measured sample count")
        stats[n] = dict(first_ms=median(t[0] for t in times) / 1e6,
                        decode15_ms=median(t[-1] - t[0] for t in times) / 1e6)
    return dict(protocol="loopback-completion-sse-logprobs0-v1", options=options,
                medians=stats, samples=rows)


def identity(source):
    paths = sorted(source.glob("*.safetensors"))
    if not paths:
        raise ValueError("expected a local safetensors checkpoint")
    result = {}
    for path in [source / "config.json", source / "tokenizer.json", *paths]:
        with path.open("rb") as file:
            result[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    args = parser.parse_args()
    files = identity(args.source)
    client = HTTPConnection("127.0.0.1", args.port, timeout=120)
    try:
        result = run(client, args.model, *panel(args.source, 42))
        result.update(local_source_sha256=files, seed=42)
        print(json.dumps(result))
    finally:
        client.close()
