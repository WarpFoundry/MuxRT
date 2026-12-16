"""Compare complete and cropped recordings, checking every native output ID."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import base64
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from whisper_reference import JFK, WEIGHTS, TEXT, audio
from whisper_bench import wer


def native(binary, model, inputs, evaluate):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "speech"
        subprocess.run([binary, "import", model, folder], check=True, stdout=subprocess.DEVNULL)
        deploy = folder / "deploy.json"
        catalog = json.loads(subprocess.check_output([binary, "resolve", deploy]))
        plan, = catalog["plans"]
        info = dict(worker=sha256((folder / "package/worker").read_bytes()).hexdigest(),
                    version=subprocess.check_output([binary, "--version"], text=True).strip(),
                    sessions=plan["max_sessions"], gpu_mib=plan["resident_mib"][plan["compute"][0]],
                    opening=plan.get("open_batch_limit"), resume=plan.get("step_batch"))
        seq = 0

        def submit(proc, keys, trace=False):
            nonlocal seq
            batch = [dict(id=str(seq+i), model=plan["model"], task="transcribe", trace=trace,
                          input=dict(pcm_base64=base64.b64encode(inputs[key]).decode()))
                     for i, key in enumerate(keys)]
            seq += len(batch)
            proc.stdin.write(json.dumps(batch, separators=(",", ":")).encode() + b"\n")
            proc.stdin.flush()
            rows = [json.loads(proc.stdout.readline()) for _ in batch]
            rows.sort(key=lambda r: int(r["id"]))
            if [r["id"] for r in rows] != [j["id"] for j in batch]:
                raise ValueError("unmatched ID")
            return rows

        with subprocess.Popen([binary, "run", deploy], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            def transcribe(keys):
                rows = submit(proc, keys)
                if any(row["ok"]["truncated"] for row in rows):
                    raise ValueError("truncated transcription")
                return [(tokenizer.decode(r["ok"]["token_ids"], skip_special_tokens=True).strip(),
                         r["ok"]["token_ids"]) for r in rows]

            evaluate(transcribe, info)
            # Check backfill and cache isolation separately from timed runs.
            for key in ("middle", "tail"):
                info["answers"][key] = list(transcribe([key])[0])
            for keys in (["short", "full", "middle", "tail"], ["tail", "middle", "full", "short"]):
                for key, answer in zip(keys, transcribe(keys), strict=True):
                    if list(answer) != info["answers"][key]:
                        raise ValueError("recording state leaked after slot reuse")
            if info["sessions"] == 2:
                if info["opening"] != {"transcribe": 1} or info["resume"] != {"transcribe": 2}:
                    raise ValueError("unexpected execution widths")
                info["turns"] = []
                for keys in (["full", "short"], ["short", "full"]):
                    rows = submit(proc, keys, True)
                    for key, row in zip(keys, rows, strict=True):
                        if row["ok"]["token_ids"] != info["answers"][key][1]:
                            raise ValueError("trace changed result")
                        steps = row["trace"]
                        if steps[0]["phase"] != "encode_audio" or steps[0]["batch_width"] != 1:
                            raise ValueError("encoder sharing detected")
                        counts = [s["work"]["count"] for s in steps[1:]]
                        if not all(1 <= n <= 4 for n in counts) or sum(counts) != len(row["ok"]["token_ids"])+1:
                            raise ValueError("incorrect decoder work accounting")
                        widths = [s["batch_width"] for s in steps[1:]]
                        if 2 not in widths or (key == "full" and widths[-1] != 1):
                            raise ValueError("missing paired decode or solo continuation")
                        info["turns"].append([key, widths])
                for keys in (["silence", "full"], ["short", "silence"], ["full", "full"]):
                    for key, answer in zip(keys, transcribe(keys), strict=True):
                        if list(answer) != info["answers"][key]:
                            raise ValueError("recording state leaked")
                bad, good = submit(proc, ["bad", "full"])
                if "error" not in bad or good["ok"]["token_ids"] != info["answers"]["full"][1]:
                    raise ValueError("invalid audio affected a peer")
                if list(transcribe(["short"])[0]) != info["answers"]["short"]:
                    raise ValueError("slot not reusable after rejected input")
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("service failure")
        if info["sessions"] == 2:
            # Reopen this exact worker with a scheduling budget. Both paired
            # and subsequent single turns must yield after each token.
            catalog["step_slice_ms"] = 5
            bounded = folder / "bounded.json"
            bounded.write_text(json.dumps(catalog))
            with subprocess.Popen([binary, "run", bounded], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE) as proc:
                keys = ["short", "full"]
                info["bounded"] = []
                for key, row in zip(keys, submit(proc, keys, True), strict=True):
                    steps = row["trace"][1:]
                    if any(step["work"]["count"] != 1 for step in steps):
                        raise ValueError("missed a budgeted safe point")
                    if row["ok"]["token_ids"] != info["answers"][key][1]:
                        raise ValueError("budget changed transcript")
                    info["bounded"].append([key, len(steps)])
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("budgeted service failed")
        return info


def external(folder, inputs, evaluate):
    import ctranslate2
    import faster_whisper
    import numpy as np
    reference = Path(__file__).resolve().parents[2] / "evidence/whisper-tiny/reference.json"
    digest = sha256((folder / "model.bin").read_bytes()).hexdigest()
    if digest != json.loads(reference.read_text())["fp16"]:
        raise ValueError("unexpected FP16 conversion")
    model = faster_whisper.WhisperModel(str(folder), device="cuda", compute_type="float16",
                                        num_workers=2, local_files_only=True)

    def one(key):
        signal = np.frombuffer(inputs[key], "<i2").astype(np.float32) / 32768.
        segments, _ = model.transcribe(signal, language="en", task="transcribe",
                                       beam_size=1, best_of=1, temperature=0.,
                                       without_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        return "".join(s.text for s in segments).strip(), None

    info = dict(fp16=digest, faster_whisper=faster_whisper.__version__, ct2=ctranslate2.__version__)
    with ThreadPoolExecutor(2) as pool:
        evaluate(lambda keys: list(pool.map(one, keys)), info)
    return info


def evaluate(run, info):
    answers = info["answers"] = {k: list(run([k])[0]) for k in ["full", "short", "silence"]}
    info["wer"] = wer(TEXT, answers["full"][0])
    for label, case in [("solo", ["full"]), ("pair", ["full", "short"])]:
        times = info[label] = []
        for i in range(69):
            keys = case if i % 2 else case[::-1]
            start = perf_counter_ns()
            rows = run(keys)
            elapsed = perf_counter_ns() - start
            if any(list(row) != answers[k] for k, row in zip(keys, rows, strict=True)):
                raise ValueError("concurrent output differs from isolated run")
            if i >= 5:
                times.append(elapsed)
        print(label, round(median(times)/1e6, 3), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--native", type=Path)
    group.add_argument("--external", type=Path)
    args = parser.parse_args()
    pcm = audio(args.wav)
    if sha256((args.model / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        parser.error("expected original Whisper-tiny")
    inputs = dict(full=pcm, short=pcm[:160000], silence=bytes(32000), bad=b"x",
                  middle=pcm[64000:256000], tail=pcm[160000:])
    record = (native(args.native, args.model, inputs, evaluate) if args.native else
              external(args.external, inputs, evaluate))
    record.update(checkpoint=WEIGHTS, audio=JFK, gpu=subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip())
    args.output.write_text(json.dumps(record)+"\n")
