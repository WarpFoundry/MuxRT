"""Recheck plan identity, ranked scores, selection and per-block query counts."""
import gzip
import json
from pathlib import Path

from axonmill.compilers.select_regions import replay_policy

root = Path(__file__).parent
observed = json.loads(gzip.decompress((root/"checked.json.gz").read_bytes()))
for name, count in (("SharedHistory", 2), ("ForkJoin", 3)):
    folder = root/name
    data = [gzip.decompress((folder/f"run-{i}.json.gz").read_bytes()) for i in range(2)]
    policy = replay_policy(data[0], data[1:], 128, min_speedup=1.0, require_top_scores=True)
    assert policy == json.loads((folder/"policy.json").read_bytes())
    plans = json.loads((folder/"trials.json").read_bytes())["plans"]
    base, dag = plans["original"], plans["terminal_query_dag"]
    assert dag == dict(base, last_rows=dag["last_rows"])
    assert not set(dag["last_rows"]).intersection(dag["history"])
    assert len(dag["last_rows"]) > len(plans["terminal_query"]["last_rows"])
    for raw in data:
        report = json.loads(raw)
        assert report["host_sha256"] == observed["host"]
        for key in ("terminal_query_dag", "terminal_query_dag_contiguous", "terminal_query_dag_graph"):
            item = report["artifacts"][key]
            assert item["worker_sha256"] == observed["worker"]
            assert item["weights_sha256"] == dag["weights_sha256"]
            assert report["top_scores"][key] == report["top_scores"]["original"]
            for row in report["runs"]:
                if row["name"] == key:
                    assert all(r["outputs"] == row["outputs"] for r in report["runs"]
                               if r["name"] == "original" and r["panel"] == row["panel"])
    rows = observed[name][".pt2"]
    assert rows == observed[name][".onnx"]
    for length in (1, 15, 16, 17, 31, 32, 33, 47, 48):
        for block in (16, 64):
            assert rows[f"original_{block}"][str(length)] == count*length
            assert rows[f"terminal_query_dag_{block}"][str(length)] == count*((length+block-1)//block)
    print(name, len(plans), dag["last_rows"], policy["selected"])
