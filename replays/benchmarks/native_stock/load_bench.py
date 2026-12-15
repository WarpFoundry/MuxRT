"""Compare native worker loading with private file copies on Linux."""
import base64
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from tokenizers import Tokenizer

from omni_bench import PROMPT, RED, make_prompt
from whisper_reference import audio


EVIDENCE = Path(__file__).resolve().parents[2]/"evidence"
PROFILES = {"Qwen3-4B": "qk-norm", "Qwen2.5-Omni-3B": "omni"}


def request(name, root, models, wav):
    if name == "Qwen3-4B":
        with gzip.open(EVIDENCE/"native-multi"/name/"a1.json.gz") as stream:
            run = json.load(stream)
        row = next(r for r in run["rows"] if r["repeat"] == -1)
        return dict(input_ids=run["prompts"][row["id"]], max_new_tokens=8), row["tokens"][:8]
    desc = json.loads((root/"plugin.json").read_text())
    tok = Tokenizer.from_file(str(models/name/"tokenizer.json"))
    media = dict(pcm=audio(wav)[:128000], rgb=RED)
    expected = json.loads((EVIDENCE/"agent-mix/residency/modal.json").read_text())
    return dict(input_ids=tok.encode(make_prompt(desc, PROMPT, media), add_special_tokens=False).ids,
                stop_ids=[tok.token_to_id(s) for s in desc["stops"]], max_new_tokens=32,
                attachments={k:base64.b64encode(v).decode() for k,v in media.items()}), expected["outputs"]["both"]["tokens"]


def measure(worker, plan, payload, expected):
    domain, = plan["compute"]
    peak = plan["resident_mib"][domain]+plan["work_mib"][domain]
    timings = {}
    with subprocess.Popen([worker], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def ask(op, **fields):
            start = perf_counter()
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            timings[op] = timings.get(op, 0)+perf_counter()-start
            if "ok" not in reply:
                raise RuntimeError(reply)
            return reply["ok"]

        def io_bytes():
            lines = Path(f"/proc/{proc.pid}/io").read_text().splitlines()
            return int(dict(line.split(": ") for line in lines)["read_bytes"])

        ask("prepare_fixed_pool", domain=domain, peak_mib=peak,
            outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
        before = io_bytes()
        ask("load", plan=plan)
        disk = io_bytes()-before
        receipt = ask("fixed_ready", peak_mib={domain:peak})
        ask("open", request=dict(id="verify", task="generate", input=payload))
        for _ in range(64):
            result = ask("tick", id="verify")
            if "output" in result:
                break
        tokens = result["output"]["token_ids"]
        if tokens != expected:
            raise ValueError(f"incorrect tokens {tokens}")
        ask("unload")
    if proc.returncode:
        raise RuntimeError("worker failed")
    return dict(seconds=timings, read_bytes=disk, tokens=tokens, receipt=receipt)


def main(old, new, deployment, models, wav, output):
    catalog = json.loads(subprocess.check_output([old/"bin/muxrt", "resolve", deployment/"residency.json"]))
    report = {}
    for name, profile in PROFILES.items():
        plan, = [p for p in catalog["plans"] if p["model"] == name]
        workers = {arm:archive/"plugins"/profile/"worker" for arm, archive in [("old", old), ("new", new)]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"package"
            shutil.copytree(deployment/name/"package", root)
            for file, spec in plan["release"].items():
                digest = sha256()
                with (root/file).open("rb") as stream:
                    while block := stream.read(4 << 20):
                        digest.update(block)
                    os.fsync(stream.fileno())
                if digest.hexdigest() != spec["sha256"]:
                    raise ValueError(f"private copy changed {file}")
            plan["options"]["entry"] = str(root/"muxrt_model.json")
            payload, expected = request(name, root, models, wav)
            rows = []
            report[name] = dict(workers={k:sha256(v.read_bytes()).hexdigest() for k,v in workers.items()},
                                files={k:v["sha256"] for k,v in plan["release"].items()}, rows=rows)
            for pair in range(3):
                for arm in (["old", "new"] if pair%2 == 0 else ["new", "old"]):
                    # Only hint on our own copies. Record actual physical reads
                    # since the kernel may retain or reclaim pages at any time.
                    for state in ("discard", "prefetch"):
                        for file in sorted(root.glob("*.safetensors")):
                            with file.open("rb") as stream:
                                if state == "discard":
                                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                                else:
                                    while stream.read(4 << 20):
                                        pass
                        row = measure(workers[arm], plan, payload, expected)
                        rows.append(dict(pair=pair, arm=arm, state=state, **row))
                        print(name, pair, arm, state, round(row["seconds"]["load"],3),
                              row["read_bytes"], flush=True)
                        output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
