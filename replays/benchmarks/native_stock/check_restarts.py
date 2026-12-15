"""Validate the four BF16 launches and report gains in both launch orders."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_grouped_phases import fixture, measure, read


def check(root):
    source = Path(__file__).resolve().parents[2]/"evidence/agent-mix/grouped-phases"
    anchors = {name:read(source, f"bf16-{name}-group") for name in ("native","vllm")}
    prompts = fixture("native")
    control = anchors["vllm"]["trials"][0]
    records = json.loads((root/"order.json").read_text())
    tags = ("0-native", "1-vllm", "2-vllm", "3-native")
    previous = -1
    processes = set()
    rates = {}
    for tag, record in zip(tags, records, strict=True):
        if (record["tag"] != tag or record["pid"] in processes
                or not previous <= record["start_ns"] < record["finish_ns"]):
            raise ValueError("invalid launch order or overlapping runs")
        processes.add(record["pid"])
        previous = record["finish_ns"]
        engine = tag.split("-")[1]
        run = read(root,tag)
        anchor = anchors[engine]
        if (len(run["trials"]) != 3 or any(run[key] != value for key,value in anchor.items()
                                          if key != "trials")):
            raise ValueError("expected the same model, worker, GPU and settings")
        trials = [measure(t,prompts,control,engine,run["version"]) for t in run["trials"]]
        rates[tag] = {key:median(t[key] for t in trials) for key in trials[0]}
    changes = []
    for native, reference in ((tags[0],tags[1]), (tags[3],tags[2])):
        changes.append({k:100*(rates[native][k]/value-1)
                        for k,value in rates[reference].items()})
    return dict(launches=rates, change_pct=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    result = check(args.root)
    print(json.dumps(result,indent=2))
    if args.require_gains and any(row[k] <= 0 for row in result["change_pct"]
                                 for k in ("prefill", "decode")):
        raise SystemExit("both stages must improve in both orders")
