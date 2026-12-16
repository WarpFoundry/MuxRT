"""Run alternating BF16 and NVFP4 pairs on an idle 16 GiB SM120 card."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from client_burst import streamed
from staggered_panel import identity, reduction_receipt, schedule, schedule_digest

SEED = 408024
ORDER = ("before", "after", "after-reverse", "before-reverse")


def cases(model):
    return schedule(model, True, quality_seed=SEED)[:8]


def run(binary, models, panels, root):
    deploy = root/"deploy.json"
    rows = []
    receipts = {}
    for tag, model in models.items():
        subprocess.run([binary, "import", model, root/tag], check=True, stdout=subprocess.DEVNULL)
        rows.append(dict(path=tag+"/package", device="gpu", prewarm=False))
    deploy.write_text(json.dumps(dict(models=rows)))
    snapshot = subprocess.check_output([binary, "resolve", deploy])
    live = root/"catalog.json"
    live.write_bytes(snapshot)
    plans = json.loads(snapshot)["plans"]
    for tag, model in models.items():
        plan, = [p for p in plans if p["model"] == model.name]
        device, = plan["compute"]
        with (root/tag/"package/worker").open("rb") as worker:
            digest = file_digest(worker, "sha256").hexdigest()
        receipts[tag] = dict(reduction_receipt(root/tag, plan), worker=digest,
                             layout=plan["options"].get("muxrt_resident_layout"),
                             resident=plan["resident_mib"][device], work=plan["work_mib"][device],
                             sessions=plan["max_sessions"], schedule=schedule_digest(panels[tag]), trials=[])
    with subprocess.Popen([binary, "run", live], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        key = 0
        for i in [None] + list(range(len(panels["bf16"]))):
            for tag, model in models.items():
                result = streamed(proc, model, panels[tag][i or 0], key)
                key += 2
                if i is not None:
                    receipts[tag]["trials"].append(result)
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("service failed")
    return receipts


def replay(before, after, bf16, nvfp4, output):
    output.mkdir()
    models = dict(bf16=bf16, nvfp4=nvfp4)
    panels = {key: cases(model) for key, model in models.items()}
    fingerprints = {key: identity(model) for key, model in models.items()}
    for name in ORDER:
        binary = before if name.startswith("before") else after
        print(name, flush=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["MUXRT_CACHE"] = str(root/"cache")
            trials = run(binary, models, panels, root)
        for key, data in trials.items():
            data.update(fingerprints[key])
            print(key, data["layout"], data["resident"], flush=True)
        (output/(name+".json")).write_text(json.dumps(trials)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("before", "after", "bf16", "nvfp4", "output"):
        parser.add_argument(arg, type=Path)
    replay(**vars(parser.parse_args()))
