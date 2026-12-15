"""Compare decode workers with the archived FlashInfer control and check KV writes."""
import json
from statistics import median

from check_grouped_phases import measure, read, fixture, file_digest_ids
from check_long_prefill import VERSION, WORKER, lengths
from check_recipe_pairs import ANCHORS

ROOT = ANCHORS.parent / "decode-pages"
WORKERS = {
    "rc37": WORKER,
    "fused": "b6143f14038719499c601e5d0843d98d45a072ecf961cdede68bb240d2042ad9",
    "split": "e1552b11b85a4cd52b5a4c5dfba6500f1de82104e4cb30d083bca6b643ad5a3d",
}


def compare(mode):
    name = mode + "-native-group"
    ref = read(ANCHORS.parent / "recipe-pairs" / "flashinfer", mode + "-vllm-group")
    runs = {"vllm": ref, "rc37": read(ANCHORS.parent / "long-prefill", name)}
    for step in ("fused", "split"):
        runs[step] = read(ROOT / step, name)
    prompts = fixture("native")
    rates = {}
    for label, run in runs.items():
        engine = "vllm" if label == "vllm" else "native"
        if (run["engine"] != engine or run["files"] != ref["files"] or run["gpu"] != ref["gpu"]
                or run["concurrency"] != 2 or run["input_sha256"] != file_digest_ids(prompts)
                or len(run["trials"]) != 3):
            raise ValueError(f"unexpected workload in {label}")
        if engine == "native" and (run["worker"] != WORKERS[label] or run["version"] != VERSION):
            raise ValueError(f"unexpected binary in {label}")
        trials = [measure(t, prompts, ref["trials"][0], engine, run["version"]) for t in run["trials"]]
        rates[label] = {k: median(t[k] for t in trials) for k in ("prefill", "decode")}
    for width in (1, 2):
        sweep = json.loads((ROOT / f"sweep-{width}.json").read_text())
        if (sweep["gpu"] != ref["gpu"][0]["name"] or sweep["vllm"] != ref["version"]
                or sweep["lengths"] != 1024 or sweep["elements"] != width*1024*32*128
                or sweep["mismatches"] or sweep["failed_lengths"]
                or sweep["cache_mismatches"] or sweep["failed_cache_lengths"]):
            raise ValueError(f"invalid attention or KV sweep at width {width}")
    mixed = {}
    for step, worker in WORKERS.items():
        folder = ANCHORS.parent / "long-prefill" if step == "rc37" else ROOT / step
        result = lengths(ANCHORS.parent / "length-pairs", mode, candidate=(folder, VERSION, worker))
        if result["native"]["first_difference"]:
            raise ValueError(f"mixed-length tokens changed for {step}")
        mixed["vllm"] = result["vllm"]
        mixed[step] = result["native"]
    return dict(chat=rates, lengths=mixed)


if __name__ == "__main__":
    print(json.dumps({mode: compare(mode) for mode in ("bf16", "nvfp4")}, indent=2))
