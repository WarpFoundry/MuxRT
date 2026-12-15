"""Open-loop four-model replay against a prewarmed MuxRT deployment."""
import argparse
import base64
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from queue import Queue
import subprocess
from threading import Event, Thread
from time import perf_counter, sleep

import numpy as np
from tokenizers import Tokenizer

from paired import Monitor
from whisper_bench import wer
from whisper_reference import TEXT, audio

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"
MODELS = dict(chat="Qwen3-4B", decision="SmolLM2-135M-Instruct",
              image="stable-diffusion-v1-5", speech="whisper-tiny")
PRIORITY = dict(chat=0, decision=2, image=0, speech=4)


def prepare(binary, models, directory):
    directory.mkdir(parents=True, exist_ok=False)
    entries = []
    for name in MODELS.values():
        subprocess.run([binary, "import", models/name, directory/name],
                       check=True, stdout=subprocess.DEVNULL)
        entries.append(dict(path=name+"/package", device="gpu", prewarm=True))
    deploy = directory/"deploy.json"
    deploy.write_text(json.dumps(dict(models=entries)))
    return deploy


def fixtures(models, wav, ref):
    cases = {}
    for role, count in [("chat", 64), ("decision", 8)]:
        path = EVIDENCE/"native-multi"/MODELS[role]/"a1.json.gz"
        with gzip.open(path, "rt") as f:
            run = json.load(f)
        cases[role] = [
            ("generate", dict(input_ids=run["prompts"][r["id"]], max_new_tokens=count),
             r["tokens"][:count]) for r in run["rows"] if r["repeat"] == -1
        ]
    sd = EVIDENCE/"sd15"
    image = json.loads((sd/"quality.json").read_text())[0]
    noise = ref/"0-initial.npy"
    expected = json.loads((sd/"fixtures.json").read_text())["cases"][0]["sha256"]
    if sha256(noise.read_bytes()).hexdigest() != expected[noise.name]:
        raise ValueError("wrong image fixture")
    cases["image"] = [("text-to-image", dict(prompt=image["prompt"], steps=20,
                      guidance=7.5, noise=np.load(noise).flatten().tolist()), image["rgb_sha256"])]
    cases["speech"] = [("transcribe", dict(pcm_base64=base64.b64encode(audio(wav)).decode()), TEXT)]
    tok = Tokenizer.from_file(str(models/MODELS["speech"]/"tokenizer.json"))

    def validate(role, result, expected):
        if role == "image":
            value = sha256(bytes(result["rgb"])).hexdigest()
        elif role == "speech":
            value = tok.decode(result["token_ids"], skip_special_tokens=True).strip()
            if result["truncated"] or wer(expected, value) != 0:
                raise ValueError(value)
            return value
        else:
            value = result["token_ids"]
        if value != expected:
            raise ValueError(f"{role} output differs from isolated reference")
        return value
    return cases, validate


def arrivals(cycles, stress):
    for i in range(cycles):
        start = 6000*i
        yield start, "image", i
        for j in range(2):
            yield start+100+3000*j, "chat", 2*i+j
        for j in range(10):
            yield start+375+600*j, "decision", 10*i+j
        count = 20 if stress else 2
        for j in range(count):
            yield start+225+(6000//count)*j, "speech", count*i+j


def run_panel(distribution, events, cases, validate, replies):
    schedule, pending = [], {}
    for due, role, n in events:
        task, payload, expected = cases[role][n % len(cases[role])]
        key = f"{distribution}-{role}-{n}"
        priority = PRIORITY[role] if distribution in ("priority", "sliced") else 0
        if role == "image" and distribution == "sliced":
            payload = dict(payload, cooperative=True)
        line = json.dumps(dict(id=key, model=MODELS[role], task=task, input=payload,
                               priority=priority, trace=True)).encode()+b"\n"
        schedule.append((due, key, line))
        pending[key] = (role, due, expected)
    start = perf_counter()
    for due, key, line in schedule:
        sleep(max(0, start+due/1000-perf_counter()))
        sent = (perf_counter()-start)*1000
        pending[key] += (sent,)
        replies.send(line)
    rows = []
    while pending:
        end, raw = replies.queue.get(timeout=120)
        if not raw:
            raise RuntimeError("service closed before all replies arrived")
        reply = json.loads(raw)
        if "ok" not in reply:
            raise RuntimeError(str(reply)[:500])
        key = reply["id"]
        role, due, expected, sent = pending.pop(key)
        result = validate(role, reply["ok"], expected)
        trace = reply["trace"]
        if role == "image":
            phases = [s["phase"] for s in trace]
            sliced = distribution == "sliced"
            if (phases.count("denoise") != 20 or phases.count("unet_block") != 400*sliced
                    or phases.count("vae_block") != 13*sliced or phases[-1] != "decode_image"):
                raise ValueError("wrong image boundaries")
        finish = (end-start)*1000
        rows.append(dict(id=key, role=role, due_ms=due, sent_ms=sent, finish_ms=finish,
                         latency_ms=finish-due, result=result,
                         steps=[[s["phase"], s["dispatch_us"], s["finish_us"]] for s in trace]))
    elapsed = max(r["finish_ms"] for r in rows)/1000
    stats = {}
    for role in MODELS:
        values = sorted(r["latency_ms"] for r in rows if r["role"] == role)
        stats[role] = dict(count=len(values), p50_ms=values[ceil(len(values)*.5)-1],
                           p99_ms=values[ceil(len(values)*.99)-1])
    return dict(mode=distribution, seconds=elapsed, requests_s=len(rows)/elapsed,
                stats=stats, rows=rows)


class Replies:
    def __init__(self, worker):
        self.queue = Queue()
        self.worker = worker

        def read():
            for raw in worker.stdout:
                self.queue.put((perf_counter(), raw))
            self.queue.put((perf_counter(), None))
        Thread(target=read, daemon=True).start()

    def send(self, line):
        self.worker.stdin.write(line)
        self.worker.stdin.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "models", "wav", "reference", "directory", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--stress", action="store_true")
    p.add_argument("--modes", nargs="+", choices=["equal", "priority", "sliced"], default=["equal", "priority"])
    args = p.parse_args()
    if args.cycles < 1:
        p.error("expected positive cycles")
    cases, validate = fixtures(args.models, args.wav, args.reference)
    deploy = args.directory/"deploy.json" if args.reuse else prepare(args.binary, args.models, args.directory)
    monitor = Monitor()
    report = dict(cycles=args.cycles, stress=args.stress, priority=PRIORITY, panels=[],
                  workers={name: sha256((args.directory/name/"package/worker").read_bytes()).hexdigest()
                           for name in MODELS.values()})
    with subprocess.Popen([args.binary, "run", deploy], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True) as worker:
        replies = Replies(worker)
        stop = Event()
        peaks = []
        def sample():
            while not stop.is_set():
                peaks.append(monitor.sample(worker.pid))
                stop.wait(.02)
        watcher = Thread(target=sample)
        watcher.start()
        try:
            warm = run_panel("warm", [(0, r, 0) for r in MODELS], cases, validate, replies)
            report["warmup_s"] = warm["seconds"]
            for mode in args.modes:
                row = run_panel(mode, sorted(arrivals(args.cycles, args.stress)), cases, validate, replies)
                report["panels"].append(row)
                print(mode, row["seconds"], row["stats"], flush=True)
                report["peak_mib"] = max(peaks)/2**20
                args.output.write_text(json.dumps(report)+"\n")
        finally:
            stop.set()
            watcher.join()
            worker.stdin.close()
            if worker.poll() is None:
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
        if worker.returncode:
            raise RuntimeError("service failed")


if __name__ == "__main__":
    main()
