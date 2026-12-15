"""Verify the CUDA memory regression with only the retained replay reports."""
from pathlib import Path

from check_agent_mix import read, check


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dense(before, after):
    names = {"Qwen3-4B", "Qwen3-0.6B", "SmolLM2-135M-Instruct"}
    require(before.keys() == after.keys() == names, "wrong dense model coverage")
    for name in sorted(names):
        a, b = before[name], after[name]
        for old, new in zip(a["runs"], b["runs"], strict=True):
            for field in ("outputs", "width", "phases"):
                require(old[field] == new[field], f"{name} changed {field}")
        require([r["width"] for r in b["runs"]] == [2, 2, 1, 2], "wrong graph coverage")
        for i, row in enumerate(b["runs"]):
            decoded = 3 if i else 0
            require(row["phases"] == ["prefill"]*4 + ["decode"]*decoded, "wrong phase coverage")
            require(len(row["outputs"]) == row["width"] and
                    all(len(x) == decoded+1 for x in row["outputs"]), "incomplete tokens")
            memory = row["receipt"]
            require(memory["used_bytes"] == memory["high_water_bytes"] == b["activation"]["used_bytes"]
                    <= memory["pool_limit_bytes"] <= memory["backed_bytes"], "unexpected allocation")
            require(memory["driver_mib"] <= memory["peak_mib"] < a["activation"]["peak_mib"],
                    "unexpected driver usage or grant")
        require(b["runs"][1]["outputs"] == b["runs"][3]["outputs"], "page reuse changed output")
        print(name, a["activation"]["peak_mib"], "->", b["activation"]["peak_mib"], "MiB granted")


def main():
    root = Path(__file__).resolve().parents[2]/"evidence"
    folder = root/"agent-mix"/"capacity"
    dense(read(folder/"dense-before.json"), read(folder/"dense-after.json"))
    images = read(root/"sd15"/"quality.json")
    for mode in ["plain", "cooperative"]:
        actual = read(folder/f"plan-{mode}.json.gz")
        require(len(actual) == len(images) == 3, "incomplete image panel")
        for pair, target in zip(actual, images):
            require(pair["rgb_sha256"] == target["rgb_sha256"], f"changed {mode} image")
    old = read(folder.parent/"comparison.json.gz")
    new = read(folder/"planned-mix.json.gz")
    for key in ("cycles", "stress", "priority", "binary_sha256"):
        require(new[key] == old[key], f"changed {key}")
    require(not old["independent"] and not new["independent"], "unexpected process layout")
    baseline, = (panel for panel in old["panels"] if panel["mode"] == "grouped")
    candidate, = new["panels"]
    require(candidate["mode"] == "grouped" and len(baseline["rows"]) == 165, "wrong workload")
    check(candidate, check(baseline))
    require(0 < new["peak_mib"] < old["peak_mib"], "memory did not improve")
    print("sampled peak", old["peak_mib"], "->", new["peak_mib"], "MiB")


if __name__ == "__main__":
    main()
