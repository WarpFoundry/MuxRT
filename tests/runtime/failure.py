"""A timed-out plugin must release its process and physical reservation so a queued peer can run."""

import json
from pathlib import Path
import subprocess
import tempfile
from tests.harness import binaries

root = Path(__file__).resolve().parents[2]
example = root / "tests/fixtures/linear"
with tempfile.TemporaryDirectory() as temp:
    d = Path(temp)
    catalog = json.loads((example / "catalog.json").read_text())
    catalog["devices"]["cpu:0"] = 30
    catalog["plugins"]["projector"]["args"] = [str(example / "worker.py")]
    ok = catalog["plans"][0]
    ok["options"]["weights"] = str(example / "weights.json")
    catalog["plugins"]["stalled"] = {
        "program": "python3",
        "args": ["-c", "import sys,time;sys.stdin.readline();time.sleep(60)"],
    }
    bad = {
        **ok,
        "id": "stalled",
        "plugin": "stalled",
        "options": {"worker_timeout_ms": 150},
    }
    catalog["plans"].append(bad)
    manifest = d / "catalog.json"
    manifest.write_text(json.dumps(catalog))
    req = json.loads((example / "requests.jsonl").read_text())
    lines = [
        dict(req, id="bad", plan="stalled", priority=10),
        dict(req, id="good", plan=ok["id"]),
    ]
    p = subprocess.run(
        [binaries.muxrt(), "run", manifest],
        input="".join(json.dumps(r) + "\n" for r in lines),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    rows = {r["id"]: r for r in map(json.loads, p.stdout.splitlines())}
    assert "timed out" in rows["bad"]["error"] and rows["good"]["ok"]["vectors"] == [
        [1, 0],
        [0, 1],
    ]
