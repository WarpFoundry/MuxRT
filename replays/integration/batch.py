"""Submit simultaneous embedding requests and verify protocol batching and failure isolation."""

import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
model = root / "tests/fixtures/linear"
job = json.loads((model / "requests.jsonl").read_text())
jobs = [dict(job, id=str(i)) for i in range(24)]
jobs[7]["input"] = {"vectors": [[1, 2]]}
p = subprocess.run(
    [root / "target/release/muxrt", "run", model / "catalog.json"],
    input="".join(json.dumps(j) + "\n" for j in jobs),
    text=True,
    capture_output=True,
    check=True,
    timeout=20,
)
out = {r["id"]: r for r in map(json.loads, p.stdout.splitlines())}
assert len(out) == len(jobs)
assert "error" in out.pop("7")
assert all(r["ok"]["vectors"] == [[1, 0], [0, 1]] for r in out.values())
assert any(
    (r["trace"][0].get("resources") or {}).get("batch_requests", 0) > 1
    for r in out.values()
)
