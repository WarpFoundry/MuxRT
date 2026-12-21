"""Replay both rounds of protected selection and compare the two bundle receipts."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parent
for name in sys.argv[2:] or ("smol", "qwen"):
    folder = root/name
    before = json.loads((folder/"sources.json").read_bytes())
    after = json.loads((folder/"upgrade.json").read_bytes())
    graph = before["physical_plan_sha256"]
    assert graph == after["tuning"]["protected_graph_sha256"]
    assert before["checked"] == after["checked"]
    for key in ("host_sha256", "planner_sha256"):
        assert before[key] == after[key]
    for key in ("package/worker", "deploy.json", "package/weights.bin"):
        assert before["files"][key] == after["files"][key]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for key in ("run-0", "run-1", "policy"):
            (path/key).write_bytes(gzip.decompress((folder/f"{key}.json.gz").read_bytes()))
        subprocess.run([sys.argv[1], "select-graph-v1", path/"run-0", "--repeat", path/"run-1",
                        "--max-session-mib", "128", "--min-speedup", "1", "--decode-first",
                        "--require-top-scores", "--protect-graph", graph, "--verify-policy", path/"policy"],
                       check=True, stdout=subprocess.DEVNULL)
        policy = json.loads((path/"policy").read_bytes())
        assert policy["selected"] == after["tuning"]["selected"]
        assert policy["artifact"]["graph_sha256"] == after["physical_plan_sha256"] == after["tuning"]["graph_sha256"]
        for key in ("run-0", "run-1"):
            report = json.loads((path/key).read_bytes())
            assert report["host_sha256"] == before["host_sha256"]
            for receipt in (before, after):
                item, = (row for row in report["artifacts"].values()
                         if row["graph_sha256"] == receipt["physical_plan_sha256"])
                for field, file in (("manifest", "muxrt_model.json"), ("worker", "worker"), ("weights", "weights.bin")):
                    assert item[field+"_sha256"] == receipt["files"]["package/"+file]
        print(name, len(report["artifacts"]), policy["selected"], graph == after["physical_plan_sha256"])
