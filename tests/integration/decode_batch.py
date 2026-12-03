"""Submit overlapping real chat requests and compare batched tokens to independent native runs."""

import argparse
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("catalog", type=Path)
p.add_argument("--binary", type=Path, default=root / "target/release/muxrt")
p.add_argument("--reference", type=Path, help="archived per-request token IDs")
a = p.parse_args()
jobs = [
    dict(
        id=str(i),
        task="chat",
        trace=True,
        input=dict(
            messages=[
                dict(
                    role="user", content="Copy exactly: " + ("red blue green gold " * n)
                )
            ],
            chat_template_kwargs={"enable_thinking": False},
            max_tokens=24,
        ),
    )
    for i, n in enumerate((11, 14, 17))
]


def run(jobs):
    values = subprocess.run(
        [a.binary, "run", a.catalog],
        input="".join(json.dumps(x) + "\n" for x in jobs),
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    rows = [json.loads(l) for l in values.stdout.splitlines()]
    if any("error" in r for r in rows):
        raise RuntimeError(rows)
    return {r["id"]: r for r in rows}


baselines = {job["id"]: run([job])[job["id"]]["ok"] for job in jobs}
together = run(jobs)
result = {}
for i, r in together.items():
    ticks = [t for t in r["trace"] if t["phase"] == "decode_batch"]
    assert r["ok"] == baselines[i] and ticks, (i, r["ok"], baselines[i], ticks)
    result[i] = dict(
        token_ids=r["ok"]["token_ids"],
        equal=True,
        batch_sizes=[t["resources"]["batch_requests"] for t in ticks],
    )
if a.reference:
    expected = json.loads(a.reference.read_text())
    assert result.keys() == expected.keys()
    for key, row in result.items():
        assert row["token_ids"] == expected[key]["token_ids"], key
print(json.dumps(result, indent=2))
