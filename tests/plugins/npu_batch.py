"""Dispatch independent single-sample requests on real fixed-width Intel NPU graphs."""

import argparse
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import pprint
import subprocess
import sys
import tempfile

import numpy as np

from tests.plugins.intel_npu import sha, tensor
from tests.plugins.npu_profiles import model_package
from tests.integration.service import ROOT


def package(root, fixture, pair, *, batch_resident_mib=None):
    model_package(root, fixture, pair)
    manifest = root / "muxrt_model.py"
    spec = ast.literal_eval(ast.parse(manifest.read_text()).body[0].value)
    single, double = spec["targets"]["intel-npu"]
    for field in ("profile", "files"):
        del single[field]
    single["provider_options"]["batch_graphs"] = {"2": double["provider_options"]}
    single.update(
        batch={"classify-image": 2},
        work_mib={"cpu:0": 16},
        load_work_mib={"cpu:0": 8},
        batch_work_mib=[{"cpu:0": 8}, {"cpu:0": 16}],
        session_mib={},
    )
    if batch_resident_mib is not None:
        single["batch_resident_mib"] = batch_resident_mib
    spec["targets"]["intel-npu"] = single
    manifest.write_text("MUXRT_MODEL = " + pprint.pformat(spec) + "\n")
    return json.loads(
        subprocess.check_output([sys.executable, ROOT / "products/muxrt/tools/catalog.py", "--legacy-elastic", root])
    )


def trial(fixture, pair, root):
    folder = root / "model"
    folder.mkdir()
    catalog = package(folder, fixture, pair)
    (plan,) = catalog["plans"]
    dataset = fixture / "test_data_set_0"
    ((name, sample),) = tensor(dataset / "input_0.pb").items()
    ((out_name, oracle),) = tensor(dataset / "output_0.pb").items()
    image = np.array(sample["values"]).reshape(sample["shape"])
    mirror = image[..., ::-1].flatten().tolist()
    jobs = []
    for i in range(16):
        data = dict(sample, values=sample["values"] if i % 2 == 0 else mirror)
        jobs.append(
            dict(
                id=str(i),
                model=plan["model"],
                task=plan["tasks"][0],
                input={"tensors": {name: data}},
                trace=True,
            )
        )
    # Correct shape metadata passes admission. A partially decoded invalid row reaches the worker.
    jobs[2]["input"]["tensors"][name]["values"] = [*sample["values"][:-1], "bad"]
    counter = (
        Path("/sys/bus/pci/devices")
        / plan["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    path = root / "catalog.json"
    reference = {}
    record = dict(
        device=plan["compute"][0],
        revision=plan["options"]["revision"],
        single_sha256=sha(fixture / "mnist.blob"),
        pair_sha256=sha(pair),
        runs={},
    )
    for limit, work in enumerate(plan["batch_work_mib"], start=1):
        catalog["devices"]["cpu:0"] = plan["resident_mib"]["cpu:0"] + work["cpu:0"]
        path.write_text(json.dumps(catalog))
        start = int(counter.read_text())
        raw = subprocess.check_output(
            [ROOT / "target/release/muxrt", "run", path],
            input="".join(json.dumps(job) + "\n" for job in jobs),
            env=env,
            text=True,
            timeout=30,
        )
        busy = int(counter.read_text()) - start
        outputs = {r["id"]: r for r in map(json.loads, raw.splitlines())}
        assert busy > 0 and len(outputs) == len(jobs)
        assert "outside declared element type" in outputs["2"]["error"]
        turns = {}
        errors = []
        for job in jobs:
            if job["id"] == "2":
                continue
            r = outputs[job["id"]]
            scores = r["ok"]["tensors"][out_name]
            assert scores["shape"] == [1, 10]
            index = int(job["id"]) % 2
            if limit == 1:
                expected = reference.setdefault(index, scores["values"])
            else:
                expected = reference[index]
            np.testing.assert_allclose(scores["values"], expected, atol=0.1, rtol=0.02)
            errors.append(max(abs(x - y) for x, y in zip(scores["values"], expected)))
            (tick,) = r["trace"]
            width = tick["batch_width"]
            t = tick["resources"]
            assert (
                width <= limit
                and tick["reserved_work_mib"] == plan["batch_work_mib"][width - 1]
            )
            assert t.get("graph_batch_width", 1) == width
            submission = (width, t["completed_submissions"])
            row = (tick["turn"], t.get("valid_rows", 1), t["submit_and_wait_us"])
            assert turns.setdefault(submission, row) == row
        assert sum(n for _, n, _ in turns.values()) == 15
        if limit == 1:
            np.testing.assert_allclose(
                reference[0], oracle["values"], atol=0.1, rtol=0.02
            )
            assert not np.allclose(reference[0], reference[1])
        else:
            assert any(w == 2 and n == 1 for (w, _), (_, n, _) in turns.items()), turns
        record["runs"][limit] = dict(
            valid_samples=15,
            rejected=1,
            busy_delta_us=busy,
            submissions=len(turns),
            batch2_submissions=sum(w == 2 for w, _ in turns),
            submit_and_wait_total_us=sum(us for _, _, us in turns.values()),
            max_abs_vs_single=max(errors),
        )
    # Direct protocol boundary lets us check that an entirely invalid batch submits zero graphs.
    options = deepcopy(plan["options"])
    for source in [options, options["batch_graphs"]["2"]]:
        source["blob"] = str(folder / source["blob"].removeprefix("@release/"))
    with subprocess.Popen(
        [ROOT / "build/muxrt_npu"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env | catalog["plugins"][plan["plugin"]]["env"],
    ) as worker:

        def invoke(op, **fields):
            worker.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
            worker.stdin.flush()
            return json.loads(worker.stdout.readline())["ok"]

        try:
            load = invoke("load", plan=dict(plan, options=options))
            storage = load["npu_graph_storage"]
            assert storage == dict(blob_bytes=(fixture / "mnist.blob").stat().st_size,
                                   port_bytes=(784 + 10) * 4)
            assert load["deferred_batch_widths"] == [2] and "batch_graph_sha256" not in load
            pool = load["resident_pool_bytes"]["cpu:0"]
            assert pool["allocated"] == sum(storage.values()) < pool["quota"]
            rows = invoke("batch", requests=jobs[:2])
            assert all(r["ok"]["telemetry"]["graph_prepared_this_turn"] and r["ok"]["telemetry"]["completed_submissions"] == 1 for r in rows)
            grown = rows[0]["ok"]["telemetry"]["resident_pool_bytes"]["cpu:0"]
            assert grown["allocated"] == grown["quota"] == pool["quota"]
            bad = jobs[2]
            assert all(
                "error" in r
                for r in invoke("batch", requests=[bad, dict(bad, id="other")])
            )
            rows = invoke("batch", requests=jobs[:2])
            assert all(r["ok"]["telemetry"]["completed_submissions"] == 2 for r in rows)
            assert not any(r["ok"]["telemetry"]["graph_prepared_this_turn"] for r in rows)
            # Failure to materialize one declared width leaves the base graph usable.
            broken = deepcopy(options)
            broken["batch_graphs"]["2"]["sha256"] = "0" * 64
            invoke("load", plan=dict(plan, options=broken))
            failed = invoke("batch", requests=jobs[:2])
            assert all("digest mismatch" in row["error"] for row in failed)
            invoke("open", request=jobs[0])
            assert "output" in invoke("tick", id=jobs[0]["id"])
            record.update(
                base_graph_storage=storage, first_batch_graph_bytes=grown["allocated"]-pool["allocated"],
                repeated_batch_reuses_graph=True, base_survived_wide_load_failure=True, all_invalid_device_submissions=0
            )
        finally:
            invoke("unload")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "pair", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(args.fixture, args.pair, Path(tmp))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
