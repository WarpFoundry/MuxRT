"""Run or audit three rotated Whisper-tiny service comparisons."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from whisper_reference import WEIGHTS, JFK, TEXT
from whisper_bench import wer

ORDERS = (("previous", "current", "external"),
          ("current", "external", "previous"),
          ("external", "previous", "current"))


def collect(args):
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    for i, order in enumerate(ORDERS):
        for mode in order:
            external = mode == "external"
            python = args.external_python if external else sys.executable
            path = out / f"{i}-{mode}.json"
            if path.exists():
                raise FileExistsError(path)
            print(i, mode, flush=True)
            subprocess.run([python, Path(__file__).with_name("speech_pairs.py"), args.model,
                            args.wav, path, "--external" if external else "--native",
                            getattr(args, mode)], check=True)


def audit(out):
    settings = {}
    times = {}
    for i, order in enumerate(ORDERS):
        for mode in order:
            data = json.loads((out / f"{i}-{mode}.json").read_text())
            results = []
            for workload in ("solo", "pair"):
                values = data.pop(workload)
                if len(values) != 64 or any(type(t) is not int or t <= 0 for t in values):
                    raise ValueError("invalid recorded timings")
                results.append(median(values)/1e6)
            if data["checkpoint"] != WEIGHTS or data["audio"] != JFK:
                raise ValueError("input mismatch")
            if data["wer"] or wer(TEXT, data["answers"]["full"][0]):
                raise ValueError("unexpected transcription")
            if settings.setdefault(mode, data) != data:
                raise ValueError("settings or outputs changed")
            times.setdefault(mode, []).append(results)
            print(i, mode, *(round(t, 3) for t in results))
    if len({v["gpu"] for v in settings.values()}) != 1:
        raise ValueError("hardware mismatch")
    old, new = settings["previous"], settings["current"]
    if old["answers"] != new["answers"] or old["sessions"] != 1 or new["sessions"] != 2:
        raise ValueError("native token drift or unexpected session count")
    for key, widths in new["turns"]:
        if not widths or widths[0] != 2 or (key == "full" and widths[-1] != 1):
            raise ValueError("missing shared or independent turns")
    for key, rows in times.items():
        print(key, "median across starts", *(round(median(column), 3) for column in zip(*rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    options = ["previous", "current", "external", "external-python", "model", "wav"]
    for key in options:
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    if any(vars(args)[key.replace("-", "_")] for key in options):
        if not all(vars(args).values()):
            parser.error("supply all model and service paths to collect new results")
        collect(args)
    audit(args.results)
