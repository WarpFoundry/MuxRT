"""Verify preemption/resumption and concurrent CPU/GPU requests on two installed models."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def comparison_env(env):
    """Historical executables read ABI 1 environment names; current ones prefer MuxRT."""
    return {**env, **{"EDGE_" + k[6:]: v for k, v in env.items() if k.startswith("MUXRT_")}}


def journal_path(directory):
    current = directory / "muxrt.jsonl"
    previous = directory / "edge.jsonl"
    return previous if previous.exists() and not current.exists() else current


def call(path, request, *, timeout=240):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall((json.dumps(request) + "\n").encode())
        with s.makefile() as stream:
            return json.loads(stream.readline())


def chat(id, prompt, limit, priority=0):
    return dict(
        id=id,
        model="Qwen3.5-0.8B",
        task="chat",
        priority=priority,
        trace=True,
        input=dict(
            messages=[dict(role="user", content=prompt)],
            chat_template_kwargs={"enable_thinking": False},
            max_tokens=limit,
        ),
    )


def trial(catalog):
    with tempfile.TemporaryDirectory() as d:
        sock = Path(d) / "muxrt.sock"
        proc = subprocess.Popen(
            [ROOT / "target/release/muxrt", "serve", catalog, sock],
            start_new_session=True,
        )
        try:
            for _ in range(500):
                if sock.exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("service startup failed")
                time.sleep(0.01)
            classify = dict(
                id="classifier",
                model="kev-0.8b",
                task="classify",
                trace=True,
                input=dict(
                    state="The parcel was delivered to Marie.",
                    question="Who received the parcel?",
                    options=["David", "Marie"],
                ),
            )
            prompt = "Copy this line exactly:\n" + " ".join(
                ["red blue green gold"] * 14
            )
            long = chat("long", prompt, 56)
            base = call(sock, dict(long, id="alone"))
            warm = call(sock, dict(classify, id="warm"))
            assert "ok" in base and "ok" in warm, (base, warm)
            with concurrent.futures.ThreadPoolExecutor(3) as clients:
                a = clients.submit(call, sock, long)
                time.sleep(0.10)
                b = clients.submit(call, sock, chat("short", "Write only 42.", 4, 8))
                c = clients.submit(call, sock, classify)
                long_result, short_result, class_result = (
                    a.result(),
                    b.result(),
                    c.result(),
                )
            a, b, c = long_result["trace"], short_result["trace"], class_result["trace"]
            assert long_result["ok"] == base["ok"]
            assert a[0]["turn"] < b[0]["turn"] <= b[-1]["turn"] < a[-1]["turn"], (a, b)
            overlap = sum(
                max(
                    0,
                    min(x["finish_us"], y["finish_us"])
                    - max(x["dispatch_us"], y["dispatch_us"]),
                )
                for x in a + b
                for y in c
            )
            assert overlap > 0, (a, b, c)
            with concurrent.futures.ThreadPoolExecutor(1) as clients:
                fut = clients.submit(call, sock, dict(long, id="cancel-me"))
                time.sleep(0.1)
                ack = call(sock, {"cancel": "cancel-me"})
                ended = fut.result()
            assert ack.get("cancel_requested") and ended.get("error") == "cancelled", (
                ack,
                ended,
            )
            return dict(
                long=long_result,
                short=short_result,
                classifier=class_result,
                resumed_tokens_equal=True,
                scheduling_overlap_us=overlap,
                cancel=ended,
            )
        finally:
            import signal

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
    args.out.write_text(json.dumps(trial(args.catalog), indent=2) + "\n")
