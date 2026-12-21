"""Recheck the winning width on each published import."""
import json
from pathlib import Path
import subprocess
import sys

from builders.graph.batch import digest
from builders.graph.widths import jobs, outputs


def replay(host, pair, panel):
    first = json.loads((pair/"pair.json").read_bytes())["planned_from"]
    policy = pair/first/"width-policy.json"
    report = json.loads((pair/first/"width-report.json").read_bytes())
    if digest(panel) != report["workloads_sha256"]:
        raise ValueError("wrong panel")
    results = {}
    for fmt in ("pt2", "onnx"):
        folder = pair/fmt
        deploy = subprocess.check_output([host, "import", "--graph", "--select", policy,
                                          folder, "--max-session-mib", "1024"], text=True).strip()
        if Path(deploy) != folder/"deploy.json":
            raise ValueError("wrong deployment")
        graph = json.loads((folder/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]["worker_options"]["graph"]
        vocab = graph["nodes"][-1]["shape"][1]
        results[fmt] = []
        for trial, burst in zip(report["trials"], panel["bursts"], strict=True):
            lengths, count = burst["prompt_lengths"], burst["generated"]
            data = subprocess.check_output([host, "run", deploy], input=jobs(lengths, count, vocab=vocab), timeout=120)
            result = outputs(list(map(json.loads, data.splitlines())), len(lengths), count)
            if result != trial["output_sha256"]:
                raise ValueError("different burst outputs")
            results[fmt].append(result)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(__file__).with_name("widths.json").read_bytes()))
