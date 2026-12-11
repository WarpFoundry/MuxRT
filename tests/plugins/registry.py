"""Exercise HTTP cold installation, offline restart, and failed hash validation with the real host."""

import functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src/products/muxrt/tools"))
from publish import publish
from tests.harness import binaries

with tempfile.TemporaryDirectory() as tmp:
    staging = Path(tmp)
    objects = staging / "objects"
    model = root / "tests/fixtures/linear"
    http = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(SimpleHTTPRequestHandler, directory=str(objects)),
    )
    thread = Thread(target=http.serve_forever)
    thread.start()
    catalog = json.loads((model / "catalog.json").read_text())
    plan = catalog["plans"][0]
    plan["release"] = publish(
        objects,
        [f"{f}={model / f}" for f in ("worker.py", "weights.json")],
        f"http://127.0.0.1:{http.server_port}",
    )
    plan["options"]["weights"] = "@release/weights.json"
    catalog["plugins"]["projector"]["args"] = ["@release/worker.py"]
    manifest = staging / "catalog.json"

    def run():
        manifest.write_text(json.dumps(catalog))
        p = subprocess.run(
            [binaries.muxrt(), "run", manifest],
            input=(model / "requests.jsonl").read_text(),
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
            env={**os.environ, "MUXRT_CACHE": str(staging / "cache")},
        )
        return json.loads(p.stdout)

    try:
        cold = run()["ok"]
        old = plan["release"]["weights.json"]["sha256"]
        plan["release"]["weights.json"]["sha256"] = "0" * 64
        assert "digest mismatch" in run()["error"]
        plan["release"]["weights.json"]["sha256"] = old
    finally:
        http.shutdown()
        http.server_close()
        thread.join()
    assert run()["ok"] == cold == {"vectors": [[1.0, 0.0], [0.0, 1.0]]}
