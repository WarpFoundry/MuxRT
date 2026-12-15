"""Vary only the peer lifetime after identical two-row prefill."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from staggered_panel import identity, schedule, schedule_digest


def cases(model):
    # The second half of the original lookup panel repeats the same prompts.
    return [pair[::-1] if i % 2 else pair for i, pair in enumerate(schedule(model, True)[:16])]


def run(model, binary):
    panel = cases(model)
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
        result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                      schedule=schedule_digest(panel), trials=[])
        with subprocess.Popen([binary, "run", target/"deploy.json"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            for i, pair in enumerate(panel):
                trial = []
                for lifetime in (1, 64):
                    jobs = [dict(id=str(j), model=model.name, task="generate", trace=True,
                                 input=dict(input_ids=ids, max_new_tokens=lifetime if j == i % 2 else length))
                            for j, (ids, length) in enumerate(pair)]
                    print(json.dumps(jobs), file=proc.stdin, flush=True)
                    replies = sorted([json.loads(proc.stdout.readline()) for _ in pair], key=lambda r: r["id"])
                    trial.append([dict(id=r["id"], tokens=r["ok"]["token_ids"],
                                       steps=[[t["phase"], t["batch_width"], t["tokens"],
                                               t["resources"]["cached_tokens"], t["dispatch_us"]]
                                              for t in r["trace"]]) for r in replies])
                result["trials"].append(trial)
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("worker failed")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "binary", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.model, args.binary))+"\n")
