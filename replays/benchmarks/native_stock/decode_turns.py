"""Alternate warm NVFP4 services on the same GPU without overlapping requests."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dual import fixture


def launch(stack, model, binary):
    root = Path(stack.enter_context(TemporaryDirectory()))/"model"
    subprocess.run([binary, "import", model, root], check=True, stdout=subprocess.DEVNULL)
    worker = hashlib.sha256((root/"package/worker").read_bytes()).hexdigest()
    service = stack.enter_context(subprocess.Popen([binary, "run", root/"deploy.json"], text=True,
                                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE))
    return service, worker


def trial(proc, prompts, count):
    jobs = [dict(id=key, model="Qwen3-4B-NVFP4", task="generate", trace=True,
                 input=dict(input_ids=ids, max_new_tokens=count)) for key, ids, _ in prompts]
    print(json.dumps(jobs if len(jobs)==2 else jobs[0]), file=proc.stdin, flush=True)
    rows = sorted([json.loads(proc.stdout.readline()) for _ in jobs], key=lambda r: r["id"])
    for row in rows:
        if "ok" not in row:
            raise RuntimeError(row)
        if ([s["phase"] for s in row["trace"]] != ["prefill"]+["decode"]*(count-1)
                or any(s["batch_width"] != len(jobs) for s in row["trace"])):
            raise ValueError("unexpected schedule")
    ends = [max(r["trace"][i]["finish_us"] for r in rows) for i in range(count)]
    return dict(ids=[r["id"] for r in rows], tokens=[r["ok"]["token_ids"] for r in rows],
                us=[b-a for a, b in zip(ends, ends[1:])])


def run(model, base, candidate, output):
    prompts = fixture("native")
    with ExitStack() as stack:
        services, workers = zip(*(launch(stack, model, binary) for binary in (base, candidate)))
        results = []
        for width in (1, 2):
            for proc in services:
                trial(proc, prompts[:width], 32)
            for i in range(8):
                pair = prompts[2*i:2*i+width]
                samples = [None, None]
                for arm in (i%2, 1-i%2):
                    samples[arm] = trial(services[arm], pair, 512)
                if samples[0]["tokens"] != samples[1]["tokens"]:
                    raise ValueError(f"output mismatch at width {width} pair {i}")
                print(width, i, *(sum(s["us"]) for s in samples), flush=True)
                results.append(samples)
        for proc in services:
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("service failed")
        output.write_text(json.dumps(dict(workers=workers, results=results))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "base", "candidate", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
