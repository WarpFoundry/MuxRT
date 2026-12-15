"""Audit archived Qwen3 runs from the NVML-enabled archive with no tools on PATH."""
from argparse import ArgumentParser
from pathlib import Path

from check_auto_reduction import ROOT, RESULT, PLUGIN, identity, read, serial_panel, serial_rates

DATA = RESULT/"native-probe"
WORKER = "86903014d30b504514c4541e59c2bcc9700161c3bdbce5e16ff2e25fd37a889f"


def check(mode, model, libraries=False):
    folder, worker, version = DATA, WORKER, "MuxRT cuda13-preview"
    if libraries:
        folder = DATA/"libraries"
        worker = "cd76d2a9a5e5571bf651b915711cf58fdee5e49240eb7692f56f0e50b0a6dd8e"
        version = "MuxRT math-preview"
    run = read(folder, mode+"-serial")
    previous = read(RESULT, mode+"-serial")
    if (identity(model)["files"] != run["files"] or run["worker"] != worker
            or run["plugin"] != PLUGIN or run["version"] != version
            or any(run[k] != v for k, v in previous.items() if k not in ("worker", "version", "trials"))):
        raise ValueError("different deployment")
    for a, b in zip(previous["trials"], run["trials"], strict=True):
        if [r["tokens"] for r in a] != [r["tokens"] for r in b]:
            raise ValueError("generation changed")
    print(mode, run["layout"], run["resident"])
    serial_rates(serial_panel(run["tokenizer"]), run, read(ROOT, mode+"-vllm"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    parser.add_argument("--libraries", action="store_true", help="audit the private cuBLAS installation")
    args = parser.parse_args()
    check("bf16", args.bf16, args.libraries)
    check("nvfp4", args.nvfp4, args.libraries)
