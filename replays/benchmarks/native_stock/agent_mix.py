"""Open-loop four-model replay against a prewarmed MuxRT deployment."""
import argparse
import base64
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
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


def isolated_tokens(raw, keys):
    report = json.loads(raw)
    if report["model"] != MODELS["chat"] or [r["id"] for r in report["rows"]] != keys:
        raise ValueError("invalid isolated generation reference")
    outputs = [r["tokens"] for r in report["rows"]]
    if any(len(row) != 64 for row in outputs):
        raise ValueError("incomplete isolated generation")
    return outputs


def fixtures(models, wav, ref, isolated=None):
    cases = {}
    for role, count in [("chat", 64), ("decision", 8)]:
        path = EVIDENCE/"native-multi"/MODELS[role]/"a1.json.gz"
        with gzip.open(path, "rt") as f:
            run = json.load(f)
        cases[role] = [
            ("generate", dict(input_ids=run["prompts"][r["id"]], max_new_tokens=count),
             r["tokens"][:count]) for r in run["rows"] if r["repeat"] == -1
        ]
        if role == "chat" and isolated is not None:
            tokens = isolated_tokens(isolated, [r["id"] for r in run["rows"] if r["repeat"] == -1])
            cases[role] = [(task, payload, output) for (task, payload, _), output
                           in zip(cases[role], tokens, strict=True)]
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
        priority = PRIORITY[role] if distribution in ("priority", "sliced", "grouped") else 0
        if role == "image" and distribution in ("sliced", "grouped"):
            payload = dict(payload, cooperative=True, slice_ms=50 if distribution == "grouped" else 0)
        line = json.dumps(dict(id=key, model=MODELS[role], task=task, input=payload,
                               priority=priority, trace=True)).encode()+b"\n"
        schedule.append((due, key, line))
        pending[key] = (role, due, expected)
    start = perf_counter()
    for due, key, line in schedule:
        sleep(max(0, start+due/1000-perf_counter()))
        sent = (perf_counter()-start)*1000
        pending[key] += (sent,)
        replies.send(pending[key][0], line)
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
            def blocks(name, size):
                count = 0
                while phases and phases[0] == name:
                    phases.pop(0)
                    count += 1
                if distribution == "grouped":
                    return 1 <= count <= size
                return count == (size if distribution == "sliced" else 0)

            if not phases or phases.pop(0) != "condition":
                raise ValueError("missing image conditioning")
            for _ in range(20):
                if not blocks("unet_block", 20) or not phases or phases.pop(0) != "denoise":
                    raise ValueError("wrong image update boundaries")
            if not blocks("vae_block", 13) or phases != ["decode_image"]:
                raise ValueError("wrong image decoder boundaries")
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
    def __init__(self, workers):
        self.queue = Queue()
        self.workers = workers
        for worker in set(workers.values()):
            Thread(target=self.read, args=(worker,), daemon=True).start()

    def read(self, worker):
        for raw in worker.stdout:
            self.queue.put((perf_counter(), raw))
        self.queue.put((perf_counter(), None))

    def grants(self):
        # All warm replies have been drained. Query each controller exactly once.
        receipts = {}
        seen = set()
        for role, worker in self.workers.items():
            if worker in seen:
                continue
            seen.add(worker)
            self.send(role, b'{"instances":true}\n')
            _, raw = self.queue.get(timeout=30)
            if not raw:
                raise RuntimeError("service closed during memory inspection")
            for plan, state in json.loads(raw)["instances"].items():
                receipt = state["load_report"]["fixed_memory"]["receipt"]
                if not (0 < receipt["used_bytes"] <= receipt["high_water_bytes"]
                        <= receipt["pool_limit_bytes"] <= receipt["backed_bytes"]
                        <= receipt["peak_mib"] * 2**20):
                    raise ValueError(f"invalid fixed pool receipt for {plan}")
                if plan in receipts:
                    raise ValueError(f"duplicate plan {plan}")
                receipts[plan] = receipt
        if len(receipts) != len(MODELS):
            raise ValueError("missing resident worker")
        return receipts

    def send(self, role, line):
        stream = self.workers[role].stdin
        stream.write(line)
        stream.flush()


def services(stack, binary, deploy, independent):
    def start(path):
        return stack.enter_context(subprocess.Popen(
            [binary, "run", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            start_new_session=True))

    if not independent:
        return dict.fromkeys(MODELS, start(deploy))
    # Each controller sees just one plan. Keep the deployment root identical
    # so both arms use the same installed packages and artifact cache.
    models = json.loads(deploy.read_text())["models"]
    workers = {}
    for role, name in MODELS.items():
        entry, = [m for m in models if m["path"] == name+"/package"]
        path = deploy.with_name(f"only-{role}.json")
        path.write_text(json.dumps(dict(models=[entry])))
        workers[role] = start(path)
    return workers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "models", "wav", "reference", "directory", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--isolated", type=Path)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--stress", action="store_true")
    p.add_argument("--independent", action="store_true",
                   help="use a separate native controller per model")
    p.add_argument("--modes", nargs="+", choices=["equal", "priority", "sliced", "grouped"], default=["equal", "priority"])
    args = p.parse_args()
    if args.cycles < 1:
        p.error("expected positive cycles")
    isolated = args.isolated.read_bytes() if args.isolated else None
    cases, validate = fixtures(args.models, args.wav, args.reference, isolated)
    deploy = args.directory/"deploy.json" if args.reuse else prepare(args.binary, args.models, args.directory)
    monitor = Monitor()
    report = dict(cycles=args.cycles, stress=args.stress, priority=PRIORITY, panels=[],
                  workers={name: sha256((args.directory/name/"package/worker").read_bytes()).hexdigest()
                           for name in MODELS.values()})
    if isolated is not None:
        report["isolated_sha256"] = sha256(isolated).hexdigest()
    report["cooperative_yield"] = os.getenv("MUXRT_COOPERATIVE_YIELD") == "1"
    report["independent"] = args.independent
    report["binary_sha256"] = sha256(args.binary.read_bytes()).hexdigest()
    with ExitStack() as stack:
        services_by_role = services(stack, args.binary, deploy, args.independent)
        workers = set(services_by_role.values())
        replies = Replies(services_by_role)
        stop = Event()
        peaks, errors = [], []
        def sample():
            while not stop.is_set():
                try:
                    peaks.append(sum(monitor.sample(w.pid) for w in workers))
                except Exception as exc:
                    errors.append(exc)
                    return
                stop.wait(.02)
        watcher = Thread(target=sample)
        watcher.start()
        try:
            warm = run_panel("warm", [(0, r, 0) for r in MODELS], cases, validate, replies)
            report["warmup_s"] = warm["seconds"]
            report["activation_grants"] = replies.grants()
            for mode in args.modes:
                row = run_panel(mode, sorted(arrivals(args.cycles, args.stress)), cases, validate, replies)
                report["panels"].append(row)
                print(mode, row["seconds"], row["stats"], flush=True)
                if errors:
                    raise errors[0]
                report["peak_mib"] = max(peaks)/2**20
                args.output.write_text(json.dumps(report)+"\n")
        finally:
            stop.set()
            watcher.join()
            for worker in workers:
                worker.stdin.close()
            for worker in workers:
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        if errors:
            raise errors[0]
        if any(w.returncode for w in workers):
            raise RuntimeError("service failed")
        if not report["peak_mib"]:
            raise RuntimeError("missing peak memory observations")


if __name__ == "__main__":
    main()
