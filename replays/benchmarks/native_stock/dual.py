"""One outstanding 4B generation and open-loop Whisper arrivals on one GPU."""
import argparse
import base64
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

from tokenizers import Tokenizer
from agent_mix import EVIDENCE, MODELS, Replies, isolated_tokens
from paired import Monitor
from whisper_bench import wer
from whisper_reference import audio, TEXT, JFK


def fixture(engine):
    filename = "v1" if engine == "external" else "a1"
    with gzip.open(EVIDENCE/"native-multi"/MODELS["chat"]/(filename+".json.gz")) as f:
        run = json.load(f)
    return [(r["id"], run["prompts"][r["id"]], r["tokens"])
            for r in run["rows"] if r["repeat"] == -1]


def launch(stack, args):
    def start(command, env=None):
        return stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, start_new_session=True, env=env))

    if args.engine == "external":
        adapter = Path(__file__).with_name("dual_worker.py")
        return dict(chat=start([args.vllm, adapter, "chat", args.models/MODELS["chat"]]),
                    speech=start([args.whisper, adapter, "speech", args.converted],
                                 dict(os.environ, LD_LIBRARY_PATH=os.environ["ASR_LD"])))
    catalog = json.loads(args.catalog.read_text())
    catalog["plans"] = [p for p in catalog["plans"]
                        if p["model"] in (MODELS["chat"], MODELS["speech"])]
    if len(catalog["plans"]) != 2:
        raise ValueError("expected two plans")

    def service(plans):
        # Keep relative artifact paths anchored to the source catalog.
        from tempfile import NamedTemporaryFile
        path = stack.enter_context(NamedTemporaryFile(dir=args.catalog.parent, suffix=".json"))
        config = dict(catalog, plans=plans, prewarm=[p["id"] for p in plans])
        path.write(json.dumps(config).encode())
        path.flush()
        return start([args.binary, "run", path.name])

    if args.engine == "independent":
        return {role: service([p for p in catalog["plans"] if p["model"] == MODELS[role]])
                for role in ("chat", "speech")}
    return dict.fromkeys(("chat", "speech"), service(catalog["plans"]))


def run(args):
    prompts = fixture(args.engine)
    isolated = args.isolated.read_bytes() if args.isolated is not None else None
    checkpoint = None
    if args.channel is not None:
        if isolated is not None or args.engine == "independent":
            raise ValueError("expected one channel reference for native or external")
        isolated = args.channel.read_bytes()
        checkpoint = json.loads(isolated)
        expected = "vllm" if args.engine == "external" else "native"
        if checkpoint["engine"] != expected or checkpoint["model"] != MODELS["chat"]:
            raise ValueError("wrong channel engine")
        ref = dict(model=checkpoint["model"], rows=checkpoint["samples"][0])
    elif isolated is not None:
        if args.engine != "native":
            raise ValueError("expected native engine for isolated generation reference")
        ref = json.loads(isolated)
    if isolated is not None:
        tokens = isolated_tokens(ref, [p[0] for p in prompts])
        prompts = [(p[0], p[1], output) for p, output in zip(prompts, tokens, strict=True)]
    if args.window_ms <= 225 or len(prompts) != 16 or any(period <= 0 for period in args.period):
        raise ValueError("invalid panel")
    if args.prefill_chunk is not None and args.engine == "external":
        raise ValueError("prefill_chunk is a native generation option")
    pcm = base64.b64encode(audio(args.wav)).decode()
    tok = Tokenizer.from_file(str(args.models/MODELS["speech"]/"tokenizer.json"))
    monitor = Monitor()
    report = dict(engine=args.engine, versions={}, wav=JFK, panels=[])
    report["cooperative_yield"] = os.getenv("MUXRT_COOPERATIVE_YIELD") == "1"
    if isolated is not None:
        report["isolated_sha256"] = sha256(isolated).hexdigest()
    if args.window_ms != 18000:
        report["window_ms"] = args.window_ms
    if args.prefill_chunk is not None:
        report["prefill_chunk"] = args.prefill_chunk
    spec = json.loads(args.catalog.read_text())
    report["files"] = {p["model"]: {k: v["sha256"] for k, v in p["release"].items()}
                       for p in spec["plans"] if p["model"] in (MODELS["chat"], MODELS["speech"])}
    if checkpoint is not None:
        from hashlib import file_digest
        for name, digest in report["files"][MODELS["chat"]].items():
            if name.endswith(".safetensors") or name == "config.json":
                source = args.models/MODELS["chat"]/name
                with source.open("rb") as f:
                    if checkpoint["files"][name] != digest or file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError("channel model files differ")
    if args.engine == "external":
        digest = sha256((args.converted/"model.bin").read_bytes()).hexdigest()
        if digest != json.loads((EVIDENCE/"whisper-tiny/reference.json").read_text())["fp16"]:
            raise ValueError("wrong converted checkpoint")
        report["fp16"] = digest
    else:
        report["binary"] = sha256(args.binary.read_bytes()).hexdigest()
    with ExitStack() as stack:
        workers = launch(stack, args)
        channel = Replies(workers)
        groups = {p.pid for p in workers.values()}

        def request(role, i):
            task, payload = ("generate", dict(input_ids=prompts[i][1], max_new_tokens=64)) if role == "chat" else (
                "transcribe", dict(pcm_base64=pcm))
            if role == "chat" and args.prefill_chunk is not None:
                payload["prefill_chunk"] = args.prefill_chunk
            return json.dumps(dict(id=f"{role}-{i}", model=MODELS[role], task=task, input=payload,
                                   priority=4 if role == "speech" else 0)).encode()+b"\n"

        def receive():
            end, line = channel.queue.get(timeout=180)
            if not line:
                raise RuntimeError("worker exited unexpectedly")
            reply = json.loads(line)
            if "ok" not in reply:
                raise RuntimeError(str(reply)[:300])
            role, index = reply["id"].split("-")
            i = int(index)
            value = reply["ok"]
            report["versions"].update(reply.get("versions", {}))
            if role == "chat":
                output = value["token_ids"]
                if output != prompts[i][2]:
                    raise ValueError(f"isolated {args.engine} tokens changed at {i}")
            else:
                if args.engine == "external":
                    output = value["text"]
                else:
                    if value["truncated"]:
                        raise ValueError("ASR truncated")
                    output = tok.decode(value["token_ids"], skip_special_tokens=True).strip()
                if wer(TEXT, output):
                    raise ValueError(output)
            return end, role, i, output

        for role in ("chat", "speech") * 2:
            channel.send(role, request(role, 0))
            receive()
        for period in args.period:
            jobs = [request("chat", i) for i in range(16)]
            # Same fixed arrival window regardless of the arm's completion time.
            due = list(range(225, args.window_ms, period))
            speech = [request("speech", i) for i in range(len(due))]
            sent, samples, rows = {}, [], []
            stopped = Event()

            def sample():
                while not stopped.is_set():
                    readings = [monitor.sample(g) for g in groups]
                    samples.append(sum(readings) if min(readings) > 0 else 0)
                    stopped.wait(.02)

            def inject():
                for i, line in enumerate(speech):
                    if stopped.wait(max(0, start+due[i]/1000-perf_counter())):
                        return
                    sent["speech", i] = (perf_counter()-start)*1000
                    channel.send("speech", line)

            def chat(i):
                sent["chat", i] = (perf_counter()-start)*1000
                channel.send("chat", jobs[i])

            sampler = Thread(target=sample)
            sampler.start()
            start = perf_counter()
            sender = Thread(target=inject)
            sender.start()
            try:
                chat(0)
                for _ in range(16+len(speech)):
                    end, role, i, output = receive()
                    if role == "chat" and i < 15:
                        chat(i+1)
                    actual = sent.pop((role, i))
                    rows.append(dict(role=role, index=i, output=output, sent_ms=actual,
                                     due_ms=due[i] if role == "speech" else actual,
                                     finish_ms=(end-start)*1000))
            finally:
                stopped.set()
                sender.join()
                sampler.join()
            if sent or not samples or min(samples) <= 0:
                raise ValueError("missing responses or memory samples")
            report["panels"].append(dict(period_ms=period, rows=rows, peak_bytes=max(samples),
                                         samples=len(samples)))
            args.out.write_text(json.dumps(report)+"\n")
            print(args.engine, period, round(rows[-1]["finish_ms"]), max(samples)//2**20, flush=True)
        for worker in set(workers.values()):
            worker.stdin.close()
            if worker.wait(timeout=40):
                raise RuntimeError("worker failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["external", "native", "independent"])
    for name in ("binary", "catalog", "models", "wav", "vllm", "whisper", "converted", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--period", nargs="+", type=int, default=[3000, 300])
    parser.add_argument("--prefill-chunk", type=int)
    parser.add_argument("--isolated", type=Path)
    parser.add_argument("--channel", type=Path)
    parser.add_argument("--window-ms", type=int, default=18000)
    run(parser.parse_args())
