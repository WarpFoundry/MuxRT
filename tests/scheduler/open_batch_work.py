"""Exercise ordered opening limits through an external terminal package."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness import binaries
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


MODEL = """
import time

class Reader:
    def __init__(self, plan):
        self.plan = plan

    def __call__(self, task, data):
        n = len(data["frames"])
        if self.plan in ("short", "long"):
            if (n < 4) != (self.plan == "short"):
                time.sleep(.05)
        return [n]

    def predict_batch(self, task, rows):
        lengths = [len(row["frames"]) for row in rows]
        return [{"ok": lengths} for row in rows]

def load_model(context):
    return Reader(context["plan"]["id"])
"""


def package_catalog(root, padded):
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
    return catalog


def trial(root, padded, expected):
    catalog = package_catalog(root, padded)
    plan, = catalog["plans"]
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


def routes(root):
    # Synthetic worker delays exercise the host clock and routing, not GPU speed.
    catalog = package_catalog(root, False)
    template, = catalog["plans"]
    catalog["plans"] = [dict(template, id=name) for name in ("short", "long")]
    with serve(root, catalog, dict(os.environ, MUXRT_CACHE=str(root / "cache"))) as sock:
        observed = {}

        def invoke(key, n, pin=None):
            job = dict(task="read", model=template["model"], id=key, trace=True, input={"frames": [0]*n})
            if pin:
                job["plan"] = pin
            reply = call(sock, job)
            assert reply["ok"] == [n], reply
            tick, = reply["trace"]
            bucket = (reply["plan"], n.bit_length())
            if pin:
                observed[bucket] = tick["ms"]
            else:
                assert math.isclose(tick["estimated_step_ms"], observed[bucket]), reply
            return reply["plan"]

        for name in ("short", "long"):
            for n in (1, 2, 4):
                assert invoke(f"{name}-{n}", n, name) == name
        assert invoke("shorter", 3) == "short"
        assert invoke("longer", 5) == "long"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        routes(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), False, [[2, 4], [2, 4], [1, 1], [1, 1]])
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), True, [[2], [4], [1, 1], [1, 1]])
