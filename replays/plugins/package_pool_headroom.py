"""Preserve per-release pool headroom in local, cloud, and fallback placement."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from tests.harness.service import ROOT
from tests.plugins.local_stage_placement import DEVICE


def trial(binary):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        device = root / "queue.py"
        device.write_text(DEVICE)
        pkg = root / "package"
        pkg.mkdir()
        (pkg / "model.py").write_text("raise AssertionError('model loaded during resolution')")
        (pkg / "program").write_bytes(b"test-only native artifact")
        base = dict(resident_mib={}, work_mib={}, session_mib={})
        targets = [dict(base, profile="graph", native_worker="program", outside_pool_mib=224),
                   dict(base, profile="eager", native_worker="program"),
                   dict(base, profile="python", outside_pool_mib=256)]
        manifest = dict(abi=1, model="projection", tasks=["score"], files=["model.py", "program"],
                        entrypoint="model:load", targets={"dual-queue": targets})
        (pkg / "muxrt_model.json").write_text(json.dumps(manifest))
        directory = root / "index"
        subprocess.run([sys.executable, ROOT / "src/products/muxrt/tools/publish_index.py", directory, pkg], check=True)
        (directory / "empty.json").write_text(json.dumps(dict(version=1, releases=[])))
        env = dict(os.environ, MUXRT_BIN=str(binary), MUXRT_CACHE=str(root / "cache"),
                   MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=directory)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                results = {}
                for route, row in [
                    ("local", dict(path=str(pkg))),
                    ("cloud", dict(release_index=url + "/index.json", model="projection")),
                    ("fallback", dict(release_index=url + "/empty.json", model="projection", fallback_package=str(pkg))),
                ]:
                    for profile, expected, override in [("graph", 224, None), ("eager", 192, None),
                                                        ("python", 256, None), ("graph", 0, 0)]:
                        model = dict(row, profile=profile, device="cuda:a")
                        if override is not None:
                            model["outside_pool_mib"] = override
                        dep = root / "deployment.json"
                        dep.write_text(json.dumps(dict(models=[model])))
                        cmd = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", dep, "--device-plugin", device,
                               "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
                        catalog = json.loads(subprocess.check_output(cmd, env=env))
                        plan, = catalog["plans"]
                        assert plan["compute"] == ["cuda:a"] and plan["profile"] == profile
                        assert plan["fixed_memory"]["outside_pool_mib"] == expected, (route, profile, plan)
                        if route == "fallback":
                            assert plan["options"]["muxrt_resolution"]["route"] == "fallback"
                        results[f"{route}/{profile}/{'default' if override is None else 'override'}"] = expected
                return results
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    print(json.dumps(trial(parser.parse_args().binary.resolve()), indent=2))
