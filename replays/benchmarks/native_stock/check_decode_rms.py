"""Check the fused NVFP4 decode paths against pinned vLLM trials and task panels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from check_cache_widths import stats
from check_long_prefill import ANCHORS, VERSION, lengths, measure, prepare, read, recipes

ROOT = ANCHORS.parent / "nvfp4-decode-rms"
WORKER = "463f350d5d8626018493105745456b2e52c347809395a2809dcd6789878a6c34"


def check(model, panel, *, candidate=(ROOT, VERSION, WORKER), resident=4462, layout=None):
    profile = Path(__file__).resolve().parents[3]/"extensions/dense-cuda/qk-norm/plugin.json"
    digest = sha256(profile.read_bytes()).hexdigest()
    folder, version, worker = candidate
    chat = recipes(ANCHORS.parent/"recipe-pairs", "nvfp4", model, panel,
                   flashinfer=True, candidate=candidate)
    mixed = lengths(ANCHORS.parent/"length-pairs", "nvfp4", candidate=candidate)
    for name in ("group", "choices", "sequence", "lengths", "single"):
        run = read(folder, "nvfp4-native-"+name)
        if (run["worker"] != worker or run["version"] != version or run["engine"] != "native"
                or run["device_resident_mib"] != resident or run.get("resident_layout") != layout
                or run["plugin_sha256"] != digest):
            raise ValueError(f"changed NVFP4 profile in {name}")
    current = read(folder, "nvfp4-native-single")
    ref = read(ANCHORS.parent/"long-prefill", "nvfp4-vllm-single")
    control = read(ANCHORS.parent/"recipe-pairs"/"flashinfer", "nvfp4-vllm-group")
    paired = read(folder, "nvfp4-native-lengths")
    if (ref["runtime"] != control["runtime"] or ref["version"] != control["version"]
            or len(ref["trials"]) != 2 or ref["engine"] != "vllm"):
        raise ValueError("unexpected single-request control")
    for run in (current, ref):
        if run["concurrency"] != 1 or any(run[k] != paired[k] for k in (
                "files", "gpu", "input_sha256", "panel", "output_length")):
            raise ValueError("single-session settings differ")
    prompts = [(r["id"], r["tokens"], None) for r in prepare(ref["files"]["tokenizer.json"])["rows"]]
    native = stats(current, ref["trials"][0], prompts, True)
    rates = [measure(t, ref["trials"][0], prompts) for t in ref["trials"]]
    reference = {phase: median(t[key] for t in rates) for phase, key in
                 (("prefill", "prompt_tokens_s"), ("decode", "decode_tokens_s"), ("wall", "wall_tokens_s"))}
    single = dict(native=native, vllm=reference,
                  change_pct={k: 100*(v/reference[k]-1) for k, v in native.items()})
    if mixed["native"]["first_difference"] or any(chat[k]["changed"] for k in ("choices", "sequence")):
        raise ValueError("changed output")
    return dict(single=single, chat=chat, mixed=mixed)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    results = check(args.model, args.panel)
    print(json.dumps(results, indent=2))
    if any(r["change_pct"][k] <= 0 for r in results.values() for k in ("prefill", "decode")):
        raise SystemExit("expected both phases to improve")
