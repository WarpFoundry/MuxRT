"""Run more clients than native step slots through the shared CUDA scheduler."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier

from tests.harness.package_checkpoints import serve
from tests.harness.service import call
from tests.plugins.native_step_batch_so import build_package, expected


def trial(root, chunk=4):
    target = dict(native_worker="worker", worker_options=dict(program="program", model="@release/model.bin"),
                  chunk=chunk, context=64, max_sessions=3, step_batch=dict(generate=3), open_batch=["generate"],
                  outside_pool_mib=128, resident_mib={"$device": 1024, "cpu:0": 256},
                  work_mib={"$device": 8}, session_mib={})
    spec = dict(abi=1, model="step-test", tasks=["generate"], targets=dict(cuda=target),
                files=["worker", "model.bin", "program/program.json", "program/toy.so"])
    (root / "package/muxrt_model.json").write_text(json.dumps(spec))
    deployment = dict(models=[dict(path="package", device="gpu", max_sessions=3, prewarm=False)])
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_POLICY="round-robin")
    for key in ("MUXRT_CATALOG_TOOL", "MUXRT_CATALOG_ADAPTERS"):
        env.pop(key, None)
    jobs = []
    for i in range(12):
        data = dict(tokens=[(i+j)%90 for j in range(1+2*i)], max_tokens=9+i%4)
        if i%2:
            data.update(seed=i, temperature=0.7)
        jobs.append(dict(id=f"req-{i}", model="step-test", task="generate", trace=True, input=data))
    with serve(root, deployment, env) as sock:
        barrier = Barrier(len(jobs))

        def submit(job):
            barrier.wait(timeout=15)
            return call(sock, job)

        with ThreadPoolExecutor(max_workers=len(jobs)) as clients:
            replies = list(clients.map(submit, jobs))
        turns = defaultdict(list)
        for job, result in zip(jobs, replies, strict=True):
            data = job["input"]
            tokens = expected(data["tokens"], data["max_tokens"], data.get("seed"))
            assert result.get("ok", {}).get("tokens") == tokens, result
            assert result["id"] == job["id"]
            trace = result["trace"]
            size = len(data["tokens"])
            chunks = [min(chunk, size-offset) for offset in range(0, size, chunk)]
            assert [tick["phase"] for tick in trace] == ["prefill"]*len(chunks) + ["decode"]*(len(tokens)-1)
            assert [tick["work"]["count"] for tick in trace] == chunks + [1]*(len(tokens)-1)
            assert [tick["tokens"] for tick in trace] == [0]*(len(chunks)-1) + [1]*len(tokens)
            for tick in trace:
                turns[tick["turn"]].append(tick)
        widths = defaultdict(set)
        for rows in turns.values():
            assert all(r["batch_width"] == len(rows) <= 3 for r in rows), rows
            for row in rows:
                widths[row["phase"]].add(len(rows))
        mixed = sum(len({r["phase"] for r in rows}) > 1 for rows in turns.values())
        print("observed batch widths", dict(widths), "mixed turns", mixed)
        assert mixed > 0
        assert max(widths["prefill"]) > 1 and max(widths["decode"]) == 3
        instance, = call(sock, {"instances": True})["instances"].values()
        report = instance["load_report"]["program"]
        assert report["prefill_chunk"] == chunk
        assert report["sequence_slots"] == 3 and report["step_batch_abi"] == 1
        assert not any(o.get("request") for o in call(sock, {"resources": True})["owners"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "package").mkdir()
        build_package(root / "package")
        trial(root)
