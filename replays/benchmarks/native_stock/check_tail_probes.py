"""Check Qwen3-4B compact-tail probes against native CUDA service traces."""
from argparse import ArgumentParser
import json
from pathlib import Path

from activity_trace import panel
from check_activity_trace import split
from check_client_burst import read, verify
from staggered_panel import identity, schedule_digest
from vllm_runtime import bf16_kv_bytes


def check_probes(run, hidden, inner):
    # The first 512-token single request exercises both validators.
    # Count compared BF16 elements in launch order, even if CUPTI wrote
    # its buffers out of order. The two hidden-width checks must bracket
    # gate/up, with the tile check preceding the final down comparison.
    trial = next(t for t in run["trials"] if (t["width"], t["size"]) == (1, 512))
    sizes = [blocks * threads for _, _, symbol, blocks, threads in sorted(trial["kernels"])
             if "compare_projection" in run["names"][symbol]]
    expected = [2*hidden, 4*inner, 512*hidden, 2*hidden]
    if sizes != expected:
        raise ValueError(f"expected O, gate/up, tile and down checks {expected}, got {sizes}")
    return sizes


def outputs(data):
    return [r["tokens"] for t in data["trials"] for r in t["rows"]]


def compare(root, model):
    config = json.loads((model/"config.json").read_text())
    kv = bf16_kv_bytes(config, 4)
    checkpoint = identity(model)
    worker = None
    for tokens in (1, 17):
        cases = panel(model, tokens)
        expected = dict(checkpoint, schedule=schedule_digest(cases))
        control, candidate = (read(root, f"{tag}-{tokens}") for tag in ("control", "candidate"))
        for run in (control, candidate):
            verify(run, expected, "muxrt", "bf16", kv, max_tokens=tokens)
            for trial, case in zip(run["trials"], cases, strict=True):
                split(trial, run["names"], case)
        for key in ("plugin", "layout", "version", "bf16_post_norm"):
            if control[key] != candidate[key]:
                raise ValueError(f"changed {key}")
        pair = control["worker"], candidate["worker"]
        if pair[0] == pair[1] or (worker and worker != pair):
            raise ValueError("inconsistent worker comparison")
        worker = pair
        sizes = check_probes(candidate, config["hidden_size"], config["intermediate_size"])
        if outputs(control) != outputs(candidate):
            raise ValueError("generated IDs changed")
        print(tokens, "outputs per request,", sizes, "elements checked,",
              sum(map(len, outputs(candidate))), "matching IDs")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    compare(args.directory, args.model)
