"""Replay one fixed mixed workload under each scheduler policy on the deployed models."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from tests.integration.service import call, chat, ROOT


def trial(catalog, policy):
    with tempfile.TemporaryDirectory() as temp:
        sock = Path(temp) / "muxrt.sock"
        proc = subprocess.Popen(
            [ROOT / "target/release/muxrt", "serve", catalog, sock],
            env={**os.environ, "MUXRT_POLICY": policy},
            start_new_session=True,
        )
        try:
            for _ in range(500):
                if sock.exists():
                    break
                time.sleep(0.01)
            classify = dict(
                id="warm-cpu",
                model="kev-0.8b",
                task="classify",
                trace=True,
                input=dict(
                    state="The ball is blue.",
                    question="What color is it?",
                    options=["Yellow", "Blue"],
                ),
            )
            for request in (chat("warm", "Write 42.", 4), classify):
                result = call(sock, request)
                if "ok" not in result:
                    raise RuntimeError(result)
            start = time.perf_counter()
            rows = []
            with ThreadPoolExecutor(8) as clients:
                background = clients.submit(
                    call, sock, chat("long", "Copy exactly: " + "red blue " * 45, 72)
                )
                cpus = [
                    clients.submit(call, sock, dict(classify, id="cpu" + str(i)))
                    for i in range(3)
                ]
                foreground = []
                for i in range(20):
                    time.sleep(0.025)
                    foreground.append(
                        clients.submit(
                            call,
                            sock,
                            chat(
                                "front" + str(i),
                                "What is 6 times 7? Only digits.",
                                3,
                                8,
                            ),
                        )
                    )
                front = [f.result() for f in foreground]
                back = [background.result()] + [c.result() for c in cpus]
            for row in front + back:
                if "ok" not in row:
                    raise RuntimeError(row)
                rows.append(
                    {
                        k: row[k]
                        for k in (
                            "id",
                            "plan",
                            "first_dispatch_ms",
                            "elapsed_ms",
                            "work_ms",
                        )
                    }
                )
            ix = math.ceil(0.95 * len(front)) - 1
            peaks = {}
            for row in front + back:
                for tick in row["trace"]:
                    for key, v in (tick.get("resources") or {}).items():
                        peaks[key] = max(peaks.get(key, 0), v)
            return dict(
                policy=policy,
                wall_s=time.perf_counter() - start,
                foreground=len(front),
                background=len(back),
                p95_first_dispatch_ms=sorted(r["first_dispatch_ms"] for r in front)[ix],
                p95_response_ms=sorted(r["elapsed_ms"] for r in front)[ix],
                peaks=peaks,
                requests=rows,
            )
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(
            [trial(args.catalog, p) for p in ("interactive", "round-robin")], indent=2
        )
        + "\n"
    )
