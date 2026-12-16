"""Exercise ordered opening limits through an external terminal package."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness import binaries
from tests.harness.service import ROOT


MODEL = """
class Reader:
    def __call__(self, task, data):
        return [len(data["frames"])]

    def predict_batch(self, task, rows):
        lengths = [len(row["frames"]) for row in rows]
        return [{"ok": lengths} for row in rows]

def load_model(context):
    return Reader()
"""


def trial(root, padded, expected):
    package = root / "reader"
    package.mkdir()
    rule = dict(pointer="/frames", limit=6, padded=padded)
    target = dict(resident_mib={"cpu:0": 1}, session_mib={}, work_mib={},
                  max_sessions=4, batch={"read": 4}, open_batch_work={"read": rule})
    spec = dict(abi=1, model="reader", tasks=["read"], files=[], targets={"linux-host": target})
    (package / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    catalog = json.loads(subprocess.check_output([
        sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package,
        "--device", "cpu:0", "--legacy-elastic",
    ]))
    plan, = catalog["plans"]
    assert plan["open_batch_work"] == {"read": rule}
    path = root / "catalog.json"
    path.write_text(json.dumps(catalog))
    jobs = [dict(id=str(i), task="read", model=plan["model"], input={"frames": [0]*n})
            for i, n in enumerate((2, 4, 1, 1))]
    replies = subprocess.check_output(
        [binaries.muxrt(), "run", path], input=json.dumps(jobs)+"\n", text=True,
        env=dict(os.environ, MUXRT_CACHE=str(root / "cache")), timeout=30,
    )
    rows = sorted(map(json.loads, replies.splitlines()), key=lambda row: row["id"])
    assert [row["ok"] for row in rows] == expected, rows


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), False, [[2, 4], [2, 4], [1, 1], [1, 1]])
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), True, [[2], [4], [1, 1], [1, 1]])
