"""Compare dispatcher predictions on the same installed worker and mixed requests."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory


def measure(binary, catalog, name):
    elapsed = defaultdict(list)
    error = defaultdict(list)
    tokens = []
    durations = []
    over = 0
    budget = json.loads(catalog.read_text()).get("batch_slice_ms")
    with subprocess.Popen([binary, "run", catalog], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        for burst in range(9):
            jobs = []
            for offset, size in enumerate((24, 960)):
                ids = [9707, 11, 1879, 358, 646, 1520]*(size//6)
                jobs.append(dict(id=str(2*burst+offset), model=name, task="generate", trace=True,
                                 input=dict(input_ids=ids, mix_prefill_decode=True, max_new_tokens=24)))
            print(json.dumps(jobs), file=proc.stdin, flush=True)
            replies = sorted([json.loads(proc.stdout.readline()) for _ in jobs], key=lambda r: int(r["id"]))
            turns = defaultdict(list)
            for request, reply in zip(jobs, replies, strict=True):
                if request["id"] != reply["id"] or len(reply.get("ok", {}).get("token_ids", [])) != 24:
                    raise ValueError(reply.get("error", "invalid token stream"))
                tokens.append(reply["ok"]["token_ids"])
                for step in reply["trace"]:
                    if step["batch_width"] == 2:
                        turns[step["dispatch_us"]].append(step)
            if burst:
                start = min(r["request_accepted_us"] for r in replies)
                end = max(r["trace"][-1]["finish_us"] for r in replies)
                durations.append((end-start)/1000)
            if burst == 0:
                continue
            for pair in turns.values():
                if len(pair) != 2:
                    raise ValueError("incomplete shared dispatch")
                kind = "+".join(sorted(t["phase"] for t in pair))
                if kind not in ("decode+decode", "decode+prefill"):
                    continue
                a, b = pair
                estimate = a["estimated_step_ms"]
                if estimate is None or estimate != b["estimated_step_ms"] or a["ms"] != b["ms"]:
                    raise ValueError("missing or inconsistent prediction")
                if budget and a["ms"] > budget:
                    over += 1
                elapsed[kind].append(a["ms"])
                error[kind].append(abs(a["ms"]-estimate))
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("service failed")
    if not error or (not budget and len(error) != 2):
        raise ValueError("missing mixed or uniform dispatches")
    stats = {k: dict(dispatches=len(v), mean_ms=statistics.mean(elapsed[k]),
                     mae_ms=statistics.mean(v)) for k, v in error.items()}
    stats["mean_burst_ms"] = statistics.mean(durations)
    if budget:
        stats["shared_over_budget"] = over
    return tokens, stats


def compare(before, after, model, slice_ms):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"model"
        subprocess.run([after, "import", model, folder], check=True, stdout=subprocess.DEVNULL)
        cat = json.loads(subprocess.check_output([after, "resolve", folder/"deploy.json"]))
        plan, = cat["plans"]
        path = folder/"fixed.json"
        if slice_ms:
            cat["batch_slice_ms"] = slice_ms
        path.write_text(json.dumps(cat))
        original, old = measure(before, path, plan["model"])
        current, new = measure(after, path, plan["model"])
        if original != current:
            raise ValueError("generated tokens changed")
        print(json.dumps(dict(model=model.name, slice_ms=slice_ms, before=old, after=new)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("before", "after", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--slice-ms", type=int)
    compare(**vars(parser.parse_args()))
