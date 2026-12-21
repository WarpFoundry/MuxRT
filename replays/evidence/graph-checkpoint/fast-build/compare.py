"""Compare relocated preview bundles with the same prompt panel in both orders."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from replays.benchmarks.graph_baseline import panel, run, digest

source, original, fast, output = map(Path, sys.argv[1:])
cases = panel(source, 42)
report = {}
for label, folder in (("original", original), ("fast", fast)):
    receipt = json.loads((folder/"sources.json").read_bytes())
    for name in ("bin/muxrt", "package/worker", "package/weights.bin", "deploy.json", "prefix-plan.json"):
        expected = receipt["host_sha256"] if name == "bin/muxrt" else receipt["files"][name]
        assert digest(folder/name) == expected
    report[label] = dict(receipt=receipt, plan=json.loads((folder/"prefix-plan.json").read_bytes()), runs=[])

with TemporaryDirectory(dir=output.parent) as tmp:
    for label, folder in (("original", original), ("fast", fast), ("fast", fast), ("original", original)):
        args = SimpleNamespace(host=folder/"bin/muxrt", folder=folder, published_stream=True)
        report[label]["runs"].append(run(args, "muxrt", cases, Path(tmp)/"cache"))
report["fast"]["choice"] = json.loads((fast/"plan-choice.json").read_bytes())
output.write_text(json.dumps(report, indent=2)+"\n")
