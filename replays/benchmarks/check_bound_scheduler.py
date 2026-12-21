"""Replay a published burst graph without a Python adapter or scheduler override."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from .graph_batch import outputs
from builders.graph.graph_bursts import wire


def serve(host, deploy, env, packet, path):
    with subprocess.Popen([host, "serve", deploy, path], env=env) as proc:
        try:
            deadline = time.monotonic()+30
            while not path.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("service did not start")
                time.sleep(.02)
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(60)
                conn.connect(str(path))
                conn.sendall(packet)
                with conn.makefile("rb") as stream:
                    return json.loads(stream.readline())
        finally:
            proc.terminate()


def check(host, folder, panel):
    deploy = folder/"deploy.json"
    policy = json.loads((folder/"competition/policy.json").read_bytes())
    report = json.loads((folder/"competition/run-0.json").read_bytes())
    expected = next(row["outputs"] for row in report["runs"]
                    if row["panel"] == "holdout" and row["name"] == "original")
    scheduler = policy["scheduler"]
    env = {k: v for k, v in os.environ.items()
           if k not in ("MUXRT_POLICY", "EDGE_POLICY", "MUXRT_CATALOG_TOOL", "PYTHONPATH")}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env.update(PATH=str(host.parent), MUXRT_CACHE=str(root/"cache"))
        catalog = json.loads(subprocess.check_output([host, "resolve", deploy], env=env, timeout=60))
        if catalog.get("scheduler") != scheduler:
            raise ValueError("lost scheduler during resolution")
        for case, digest in zip(panel, expected, strict=True):
            packet = wire(case)
            data = subprocess.check_output([host, "run", deploy], input=packet, env=env, timeout=90)
            rows = list(map(json.loads, data.splitlines()))
            if outputs(rows, len(case["prompts"]), case["generated"]) != digest:
                raise ValueError("unconfigured run differs from control")
        path = root/"service.sock"
        other = "interactive" if scheduler != "interactive" else "round-robin"
        for key, command in (("MUXRT_POLICY", ["run", deploy]), ("EDGE_POLICY", ["serve", deploy, path])):
            result = subprocess.run([host, *command], env=dict(env, **{key: other}), input=b"",
                                    stderr=subprocess.PIPE, timeout=30)
            if not result.returncode or b"conflicts with deployment scheduler" not in result.stderr or path.exists():
                raise ValueError("conflicting policy not rejected before service startup")
        first = serve(host, deploy, env, packet.splitlines(keepends=True)[0], path)
        if first["ok"] != next(row["ok"] for row in rows if row["id"] == "0"):
            raise ValueError("socket output differs from run")
    return dict(scheduler=scheduler, selected=policy["selected"], groups=len(panel),
                requests=sum(len(case["prompts"]) for case in panel), socket_requests=1, conflicts_rejected=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "folder", "holdout"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.host.resolve(), args.folder.resolve(), json.loads(args.holdout.read_bytes())),
                     indent=2))
