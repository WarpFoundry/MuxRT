"""Prepare disposable replay deployments and collect independent AxonMill reports."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

from builders.graph.frontends import LOADERS


def prepare(root):
    for model in ("smol", "qwen"):
        trials = Path(__file__).parent.parent/"direct-history-suite"/model/"trials.json.gz"
        plan = json.load(gzip.open(trials))["plans"]["combined_contiguous"]
        plan["decode_graph"] = True
        for ext in ("pt2", "onnx"):
            folder = root/f"{model}.{ext}-package"
            graph = LOADERS["."+ext](root/model/f"decoder.{ext}")
            graph.package(folder, root/"worker", plan=plan)
            del graph
            deploy = folder/"deploy.json"
            config = json.loads(deploy.read_bytes())
            config["direct_stream"] = dict(turns=16, cpu_placement="inherit")
            deploy.write_text(json.dumps(config))
            for n in (16, 512):
                with (root/f"{model}.{ext}{n}.json").open("x") as out:
                    subprocess.run([sys.executable, "-B", "-m", "axonmill.compilers.graph_profile",
                                    root/"bin/muxrt", folder, root/"activity.so", "--prompt-tokens", str(n),
                                    "--decode-steps", "15", "--trace-copies", "--decode-overlap"],
                                   check=True, stdout=out)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
