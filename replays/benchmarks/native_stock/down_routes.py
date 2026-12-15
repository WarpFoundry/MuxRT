"""Switch just the packed QKV input or skip residual at a first-token transition."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from staggered_panel import schedule, schedule_digest
from rms_causal import replay


def run(binary, model, folder, sweep):

    def collect(result, generate, log):
        for holdout in (False, True):
            name = "holdout" if holdout else "original"
            panel = schedule(model, True, holdout=holdout)
            if schedule_digest(panel) != sweep[name]["panel"]:
                raise ValueError("different prompts")
            rows = []
            for k, row in enumerate(sweep[name]["rows"]):
                ids = panel[k//2][k%2][0]
                tokens = row["tokens"]
                for layer in range(35):
                    if tokens[layer] != tokens[layer+1]:
                        answers = [generate(ids, f"{layer+1} {arm}")[0] for arm in (0, 1)]
                        rows.append([k, layer, *answers])
            result[name] = dict(panel=schedule_digest(panel), rows=rows)
    return replay(binary, model, folder, collect, length=1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.binary, args.model, Path(folder), json.loads(args.sweep.read_text()))
    args.output.write_text(json.dumps(result)+"\n")
