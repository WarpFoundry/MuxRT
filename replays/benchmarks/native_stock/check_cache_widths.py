"""Verify SM120 cache budgets, generated tokens and matched single and paired throughput."""
from hashlib import sha256
import json
from statistics import median

from check_grouped_phases import measure as pairs, fixture, read, file_digest_ids
from check_long_prefill import ANCHORS, VERSION, measure, prepare, tokens

ROOT = ANCHORS.parent / "bf16-cache-widths"
PREVIOUS = ANCHORS.parent / "bf16-pair-cache"
WORKER = "41d082deac75a459a3b09b590bcf98a80ccce8bc45f72b080f0dce00794b6058"
BUDGETS = {"default": (0, 8701), "half": (18, 9997), "all": (36, 11293)}


def stats(run, reference, prompts, single):
    if len(run["trials"]) != 3 or run["input_sha256"] != file_digest_ids(prompts):
        raise ValueError("unexpected trial count or input digest")
    values = []
    for t in run["trials"]:
        if single:
            for row in t:
                tokens(row)
            rates = measure(t, reference, prompts)
            values.append(dict(prefill=rates["prompt_tokens_s"], decode=rates["decode_tokens_s"],
                               wall=rates["wall_tokens_s"]))
        else:
            values.append(pairs(t, prompts, reference, run["engine"], run["version"]))
    return {key: median(t[key] for t in values) for key in values[0]}


def check(test):
    single = test == "single"
    name = "bf16-vllm-" + test
    anchor = read(ANCHORS.parent / "long-prefill" if single else PREVIOUS, name)
    control = read(ROOT, name) if single else anchor
    if any(anchor.get(key) != control.get(key) for key in (
            "version", "engine", "gpu", "files", "runtime", "panel", "output_length",
            "concurrency", "multiprocessing", "input_sha256")):
        raise ValueError("reference configuration changed")
    if test == "group":
        prompts = fixture("native")
    else:
        panel = prepare(control["files"]["tokenizer.json"])
        prompts = [(r["id"], r["tokens"], None) for r in panel["rows"]]
        if sha256((json.dumps(panel)+"\n").encode()).hexdigest() != control["panel"]:
            raise ValueError("length panel changed")
    reference = anchor["trials"][0]
    result = {"vllm": stats(control, reference, prompts, single)}
    for profile, (layers, mib) in BUDGETS.items():
        if test == "lengths" and profile != "all":
            continue
        folder = ROOT / profile
        descriptor = (folder / "plugin.json").read_bytes()
        expected = json.loads((PREVIOUS / "plugin.json").read_text())
        expected.pop("bf16_pair_layers")
        if layers:
            expected["bf16_pair_layers"] = layers
        run = read(folder, "bf16-native-" + test)
        if (json.loads(descriptor) != expected or run["worker"] != WORKER
                or run["engine"] != "native" or run["version"] != VERSION
                or run["plugin_sha256"] != sha256(descriptor).hexdigest()
                or run["device_resident_mib"] != mib
                or any(run.get(k) != control.get(k) for k in (
                    "gpu", "files", "panel", "output_length", "concurrency"))):
            raise ValueError(f"{profile} settings changed")
        result[profile] = stats(run, reference, prompts, single)
    return result


if __name__ == "__main__":
    data = {case: check(case) for case in ("single", "group", "lengths")}
    print(json.dumps(data, indent=2))
    for case in data.values():
        if any(case["all"][k] <= case["vllm"][k] for k in ("prefill", "decode")):
            raise SystemExit("expected gains in both phases")
