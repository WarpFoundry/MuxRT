"""Replay a controlled two-domain shortage on four native CUDA packages."""
import base64
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODELS = ["SmolLM2-135M-Instruct", "ddpm-cifar10-32", "whisper-tiny", "Qwen3-4B"]
HOST = [512, 256, 768, 1024]
DEVICE = [1131, 1296, 784, 9033]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def replay(binary, path, gpu, candidate):
    rng = random.Random(42)
    generate = ("generate", dict(input_ids=[9707, 11, 1879, 358, 646, 1520]*4, max_new_tokens=8))
    tasks = [
        generate,
        ("diffuse", dict(noise=[rng.gauss(0, 1) for _ in range(3072)], steps=8)),
        ("transcribe", dict(pcm_base64=base64.b64encode(bytes(32000)).decode())),
        generate,
    ]
    rows = []
    with subprocess.Popen([binary, "run", path], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        def call(**command):
            print(json.dumps(command), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

        expected = [[0], [0, 1], [0, 1, 2], [0, 3] if candidate else [3], [0, 3]]
        for n, i in enumerate([0, 1, 2, 3, 0]):
            task, payload = tasks[i]
            start = time.perf_counter_ns()
            output = call(id=str(n), model=MODELS[i], task=task, input=payload)["ok"]
            ms = (time.perf_counter_ns() - start) / 1e6
            states = call(instances=True)["instances"]
            ready = sorted(MODELS.index(k.split("@")[0]) for k, v in states.items()
                           if v["state"] == "ready")
            domains = call(resources=True)["domains"]
            held = [domains[d]["reserved_mib"] for d in ("cpu:0", gpu)]
            if ready != expected[n] or held != [sum(m[j] for j in ready) for m in (HOST, DEVICE)]:
                raise ValueError((n, ready, held))
            rows.append(dict(model=i, ready=ready, reserved_mib=held, ms=ms, output=digest(output)))
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("service shutdown failed")
    print(candidate, rows[-1]["ms"], file=sys.stderr)
    return dict(candidate=candidate, rows=rows)


def main(old, new, deployment):
    catalog = json.loads(subprocess.check_output([new, "resolve", deployment]))
    gpu, = [d for d in catalog["devices"] if d.startswith("cuda:")]
    plans = catalog["plans"]
    if not catalog.get("evict_idle_fixed") or catalog.get("prewarm") or [p["model"] for p in plans] != MODELS:
        raise ValueError("expected four cold plans in fixture order with idle retirement enabled")
    for p, host, device in zip(plans, HOST, DEVICE):
        if p["resident_mib"]["cpu:0"] > host or p["resident_mib"][gpu] + p["work_mib"][gpu] != device:
            raise ValueError("package grants differ from fixture")
        p["resident_mib"]["cpu:0"] = host
    catalog["devices"].update({"cpu:0": 1536, gpu: 10244})
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "catalog.json"
        path.write_text(json.dumps(catalog))
        runs = [replay(new if case else old, path, gpu, case) for case in (False, True, True, False)]
    if len({tuple(row["output"] for row in run["rows"]) for run in runs}) != 1:
        raise ValueError("output drift across runs")
    if runs[0]["rows"][0]["output"] != runs[0]["rows"][-1]["output"]:
        raise ValueError("output drift at revisit")
    print(json.dumps(dict(models=MODELS, host=HOST, device=DEVICE, runs=runs), indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
