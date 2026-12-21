"""Separate host graph preparation from visible inter-launch stream gaps."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def report(name):
    def runs(folder):
        return json.loads(gzip.decompress((folder / f"{name}-timing.json.gz").read_bytes()))["runs"]

    control = runs(root.parent / "graph-prefill")
    measured = runs(root)
    lines = gzip.decompress((root / f"{name}.steps.gz").read_bytes()).splitlines()
    assert len(lines) == 2 * 30 * 15
    by_length = {n: [] for n in (16, 128, 512)}
    for arm, key in enumerate(("onnx-native", "pt2-native")):
        trial, baseline = measured[key], control[key]
        assert trial["weights"] == baseline["weights"]
        for i, (row, prior) in enumerate(zip(trial["samples"], baseline["samples"], strict=True), 6):
            assert row["case"] == prior["case"] == i
            assert row["length"] == prior["length"] and row["ids"] == prior["ids"]
            start = (30 * arm + i) * 15
            steps = [list(map(float, line.split())) for line in lines[start:start + 15]]
            assert [x[0] for x in steps] == list(range(15))
            assert all(cpu > 0 and gap >= 0 and gpu > 0 for _, cpu, gap, gpu in steps)
            _, cpu, gap, gpu = map(sum, zip(*steps))
            by_length[row["length"]].append((cpu, gap, gpu, row["remaining_ms"], prior["remaining_ms"]))
    for n, values in by_length.items():
        assert len(values) == 16
        print(name, n, *(f"{median(column):.3f}" for column in zip(*values)))


for workload in ("smol", "qwen"):
    report(workload)
