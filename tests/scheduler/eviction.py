"""Drive an actual CPU worker eviction and measure the acknowledged release before reloading."""

import json
from pathlib import Path
import tempfile
import subprocess
from tests.harness import binaries

root = Path(__file__).resolve().parents[2]
model = root / "tests/fixtures/linear"
with tempfile.TemporaryDirectory() as temp:
    cat = json.loads((model / "catalog.json").read_text())
    cat["devices"]["cpu:0"] = 30
    cat["plugins"]["projector"]["args"] = [str(model / "worker.py")]
    first = cat["plans"][0]
    first["options"]["weights"] = str(model / "weights.json")
    second = dict(first, id="linear-alt", model="linear-alt")
    cat["plans"].append(second)
    catalog = Path(temp) / "catalog.json"
    catalog.write_text(json.dumps(cat))
    job = json.loads((model / "requests.jsonl").read_text())
    with subprocess.Popen(
        [binaries.muxrt(), "run", catalog],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        rows = []
        for i, p in enumerate([first, second, first]):
            print(
                json.dumps(dict(job, id=str(i), plan=p["id"])),
                file=proc.stdin,
                flush=True,
            )
            rows.append(json.loads(proc.stdout.readline()))
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
    assert all("ok" in r for r in rows)
    assert rows[1]["instance_lifecycle"][first["id"]]["last_unload"][
        "released_reservation_mib"
    ] == {"cpu:0": 24}
    assert rows[2]["instance_lifecycle"][second["id"]]["last_unload"]["ms"] > 0
    print(json.dumps(rows, indent=2))
