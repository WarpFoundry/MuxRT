"""Fetch two native package revisions on demand and replay both from the offline SDK."""

import argparse
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Thread

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def trial(binary, previous):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage = root / "objects"
        storage.mkdir()
        originals = root / "packages"
        variants = []
        inputs = [[2, 70, 3, 5], [-1, 4, 2, 3], [0, 0, 0, 0]]
        # Independent dense matrices for both physical column layouts.
        reference = [
            [[1, 0, -2, 0], [0.5, 0, 3, 0]],
            [[0.5, -1, 0, 1], [0, 0.5, 0, -2]],
        ]
        for index in range(2):
            folder = originals / str(index)
            shutil.copytree(ROOT / "src/products/muxrt/examples/native_projection", folder)
            (folder / "bin").mkdir()
            shutil.copyfile(
                binary, folder / "bin/project"
            )  # The manifest grants execute permission at installation.
            if index:
                (folder / "weights.json").write_text(
                    json.dumps(
                        dict(
                            input_width=4,
                            columns=[0, 1, 3],
                            scale=0.5,
                            packed_rows=[1, 30, 194],
                        )
                    )
                )
            variants.append(folder)

        def discover(tree, folders):
            return subprocess.run(
                [
                    sys.executable,
                    next(p for p in (tree / "src/products/muxrt/tools/catalog.py", tree / "tools/catalog.py") if p.is_file()),
                    *folders,
                    "--gpu-only",
                    "--python",
                    "/unavailable/model-python",
                ],
                capture_output=True,
                text=True,
            )

        record = {}
        if previous:
            (variants[0] / "edge_model.json").symlink_to("muxrt_model.json")
            rejected = discover(previous, variants[:1])
            assert (
                rejected.returncode
                and "entrypoint must name a Python module" in rejected.stderr
            )
            record["baseline_native_package_rejected"] = True
        built = discover(ROOT, variants)
        assert not built.returncode, built.stderr
        config = json.loads(built.stdout)
        plans = config["plans"]
        assert len(plans) == 2 and plans[0]["plugin"] == plans[1]["plugin"]
        assert plans[0]["options"]["revision"] != plans[1]["options"]["revision"]
        fetches = []

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self):
                fetches.append(self.path.lstrip("/"))
                return super().do_GET()

            def log_message(self, *args):
                pass

        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))

        def job(plan, x):
            return dict(
                id="projection",
                model=plan["model"],
                revision=plan["options"]["revision"],
                task="project",
                input=x,
            )

        def sdk(catalog, plan, messages, environment=env):
            return subprocess.run(
                [ROOT / "target/release/examples/stream_input", catalog, plan["id"]],
                input="".join(json.dumps(m) + "\n" for m in messages),
                text=True,
                capture_output=True,
                env=environment,
                timeout=60,
            )

        def expected(i, x):
            return [
                sum(w * v for w, v in zip(row, x, strict=True)) for row in reference[i]
            ]

        series = dict(
            job(plans[1], inputs[0]), id="series", task="project-series", trace=True
        )
        chunk = dict(sequence=0, end=True, data=inputs[1])
        totals = [
            a + b
            for a, b in zip(expected(1, inputs[0]), expected(1, inputs[1]), strict=True)
        ]
        record["executions"] = []
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Handler, directory=storage)
        ) as host:
            url = f"http://127.0.0.1:{host.server_port}"
            for plan in plans:
                for obj in plan["release"].values():
                    dest = storage / obj["sha256"]
                    shutil.copyfile(obj["source"], dest)
                    obj["source"] = url + "/" + dest.name
            shutil.rmtree(originals)
            thread = Thread(target=host.serve_forever)
            thread.start()
            try:
                with serve(root, config, env) as sock:
                    inventory = call(sock, {"instances": True})["instances"]
                    assert (
                        all(v["state"] == "unloaded" for v in inventory.values())
                        and not fetches
                    )
                    for i, plan in enumerate(plans):
                        assert (
                            call(sock, job(plan, []))["error"] == "input width mismatch"
                        )
                        outputs = [call(sock, job(plan, x))["ok"] for x in inputs]
                        assert outputs == [expected(i, x) for x in inputs]
                        state = call(sock, {"instances": True})["instances"][plan["id"]]
                        assert state["warmup_report"]["zero_projection"] == [0, 0]
                        details = state["load_report"]
                        exe = Path(f"/proc/{details['worker_pid']}/exe").resolve(
                            strict=True
                        )
                        assert (
                            exe.is_relative_to(root / "cache") and exe.name == "project"
                        )
                        assert (exe.stat().st_mode & 0o777) == 0o555
                        assert "NVIDIA" in details["device_name"]
                        record["executions"].append(
                            dict(
                                revision=plan["options"]["revision"],
                                gpu=details["device_name"],
                                retained_columns=details["retained_columns"],
                                outputs=outputs,
                            )
                        )
                    all_digests = {
                        o["sha256"] for p in plans for o in p["release"].values()
                    }
                    assert (
                        Counter(fetches) == Counter(all_digests)
                        and len(all_digests) == 4
                    ), fetches
                    record["downloads"] = {"code": 1, "manifest": 1, "weights": 2}
                    pids = [
                        call(sock, {"instances": True})["instances"][p["id"]][
                            "load_report"
                        ]["worker_pid"]
                        for p in plans
                    ]
                    assert pids[0] != pids[1]
                    paused = call(sock, series)
                    assert (
                        paused.get("partial") == expected(1, inputs[0])
                        and paused["next_sequence"] == 0
                    )

                    def feed(piece):
                        return call(sock, {"append_input": "series", "chunk": piece})

                    assert "error" in feed(dict(chunk, sequence=1))
                    assert "input width mismatch" in feed(dict(chunk, data=[]))["error"]
                    assert call(sock, job(plans[0], inputs[1]))["ok"] == expected(
                        0, inputs[1]
                    )
                    cancelled = dict(series, id="cancel-series")
                    assert call(sock, cancelled)["await_input"]
                    assert call(sock, {"cancel": "cancel-series"})["cancel_requested"]
                    os.kill(pids[0], signal.SIGKILL)
                    failure = call(sock, job(plans[0], inputs[0]))
                    assert failure.get("error_kind") == "worker_failure", failure
                    assert call(sock, job(plans[1], inputs[0]))["ok"] == expected(
                        1, inputs[0]
                    )
                    resumed = feed(chunk)
                    assert resumed.get("ok") == totals, resumed
                    steps = [
                        row for row in resumed["trace"] if row["phase"] == "project"
                    ]
                    assert len(steps) == 2 and all(
                        r["plan"] == plans[1]["id"] for r in steps
                    )
                    assert not any(
                        o.get("request")
                        for o in call(sock, {"resources": True})["owners"]
                    )
                    record["series"] = dict(
                        initial=paused["partial"], total=totals, steps=len(steps)
                    )
                    record["other_revision_survived_worker_exit"] = True
                # A different cache must check the digest before executing a corrupted binary.
                code = storage / plans[0]["release"]["bin/project"]["sha256"]
                with code.open("ab") as stream:
                    stream.write(b"changed")
                bad = sdk(
                    root / "catalog.json",
                    plans[0],
                    [job(plans[0], inputs[0])],
                    dict(env, MUXRT_CACHE=str(root / "bad-cache")),
                )
                assert bad.returncode and "artifact digest mismatch" in bad.stderr, (
                    bad.stderr
                )
                record["damaged_executable_rejected"] = True
            finally:
                host.shutdown()
                thread.join()
        shutil.rmtree(storage)
        for i, plan in enumerate(plans):
            out = sdk(root / "catalog.json", plan, [job(plan, inputs[0])])
            assert out.returncode == 0 and json.loads(out.stdout)["ok"] == expected(
                i, inputs[0]
            ), out.stderr
        offline_series = sdk(root / "catalog.json", plans[1], [series, chunk])
        assert offline_series.returncode == 0, offline_series.stderr
        assert [json.loads(line) for line in offline_series.stdout.splitlines()] == [
            {"partial": expected(1, inputs[0])},
            {"ok": totals},
        ]
        record["offline_sdk_revisions_verified"] = len(plans)
        return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--previous", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(trial(args.binary, args.previous), indent=2) + "\n"
    )
