"""Exercise shared GPU state slots through real open/tick_batch/cancel commands."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from tests.harness.service import ROOT
from tests.plugins.native_paged_attention import nvcc
from tests.plugins.native_step_program import cuda_domain, session
from tests.plugins.native_step_so import build_worker, reference, sample, write_program


def expected(prompt, count, seed=None):
    sequence = list(prompt)
    for _ in range(count):
        scores, token = reference(sequence)
        if seed is not None:
            fmt = f"<{len(scores)}f"
            floats = list(struct.unpack(fmt, struct.pack(fmt, *scores)))
            seed, token = sample(floats, seed, 0.7)
        sequence.append(token)
    return sequence[len(prompt):]


def start(name, prompt, count=1, **kwargs):
    return dict(op="open", request=dict(id=name, task="generate",
                input=dict(tokens=prompt, max_tokens=count, **kwargs)))


def batch(*ids):
    return dict(op="tick_batch", ids=ids, budget_ms=5)


def verify(exe, root, model):
    prepare = dict(op="prepare_fixed_pool", domain=cuda_domain(), peak_mib=1024, outside_pool_mib=128)
    options = dict(entry=str(exe), program="program", model=str(model))

    def load(width):
        return dict(op="load", plan=dict(options=options, step_batch=dict(generate=width)))

    unload = dict(op="unload")
    for key in ("max_sessions", "decode_batch"):
        invalid = load(3)
        invalid["plan"][key] = 4
        rejected = session(exe, [prepare, invalid, unload])
        assert key + " exceeds program slots" in rejected[1]["error"], rejected
    refused = session(exe, [prepare, load(4), unload])
    assert "exceeds program slots" in refused[1]["error"], refused
    prompt = [3, 1, 4]
    dump = root / "logits.bin"
    messages = [
        prepare, load(3), start("a", prompt, 4), start("b", [6], 2, seed=11, temperature=0.7),
        start("c", [9], 3), start("overflow", [1]), batch("a", "a"),
        batch("b", "a", "c"), dict(op="cancel", id="c"), start("d", [94], logits_path=str(dump)),
        batch("d", "a"), start("bad", [96]), batch("bad", "b", "a"),
        start("e", [5]), start("f", [95]), batch("f", "e"), dict(op="tick", id="a"),
        start("g", [7]), start("h", [8]), start("i", [9]), batch("i", "h", "g"), unload,
    ]
    replies = session(exe, messages)
    assert len(replies) == len(messages)
    for i, reply in enumerate(replies):
        if i not in (5, 6):
            assert "ok" in reply, (messages[i], reply)
    report = replies[1]["ok"]["program"]
    assert report["step_batch_abi"] == 1 and report["sequence_slots"] == 3
    assert "no free" in replies[5]["error"] and "duplicate" in replies[6]["error"]
    first = replies[7]["ok"]
    assert [r["id"] for r in first] == ["b", "a", "c"]
    assert [r["ok"]["work"]["count"] for r in first] == [1, 3, 1]
    assert all(r["ok"]["batch_key"] == "decode" and r["ok"]["next_phase"] == "decode" for r in first)
    mixed = replies[10]["ok"]
    assert "batch_key" not in mixed[0]["ok"]
    assert [r["ok"]["phase"] for r in mixed] == ["prefill", "decode"]
    assert mixed[0]["ok"]["output"]["tokens"] == expected([94], 1)
    scores, _ = reference([94])
    assert dump.read_bytes() == struct.pack(f"<{len(scores)}f", *scores)
    partial = replies[12]["ok"]
    assert partial[0]["error"] == "row failure"
    assert partial[1]["ok"]["output"]["tokens"] == expected([6], 2, 11)
    assert partial[2]["ok"]["output"] is None
    assert [r["error"] for r in replies[15]["ok"]] == ["step program: batch failure"] * 2
    assert replies[16]["ok"]["output"]["tokens"] == expected(prompt, 4)
    assert [r["ok"]["output"]["tokens"] for r in replies[20]["ok"]] == [
        expected([i], 1) for i in (9, 8, 7)]

    # The final sampled token is returned without consuming another context slot.
    chunked = load(3)
    chunked["plan"].update(chunk=32, context=18)
    long = list(range(17))
    tick = dict(op="tick", id="long")
    replies = session(exe, [
        prepare, chunked, start("over", long, 3), start("over", long + [2, 3]),
        start("long", long, 2, logits_path=str(dump)), tick, dict(op="cancel", id="long"),
        start("long", long, 2, logits_path=str(dump)), tick, tick, tick, unload,
    ])
    assert replies[1]["ok"]["program"]["prefill_chunk"] == 16
    assert all("exceeds step context" in replies[i]["error"] for i in (2, 3))
    for i in (5, 8):
        first = replies[i]["ok"]
        assert first["next_phase"] == "prefill" and first["tokens"] == 0 and first["output"] is None
        assert first["work"]["count"] == 16 and first["batch_key"] == "mixed"
    last = replies[9]["ok"]
    assert last["phase"] == "prefill" and last["next_phase"] == "decode" and last["tokens"] == 1
    assert last["work"]["count"] == 1
    picks = expected(long, 2)
    assert replies[10]["ok"]["output"]["tokens"] == picks
    scores = reference(long)[0] + reference(long + picks[:1])[0]
    assert dump.read_bytes() == struct.pack(f"<{len(scores)}f", *scores)


def build_package(root):
    compiler = nvcc()
    cuda = Path(compiler[0]).parent.parent
    lib = cuda / ("lib64" if (cuda / "lib64").exists() else "lib")
    exe, so, model = root / "worker", root / "fixture.so", root / "model.bin"
    build_worker(exe, cuda, os.environ.get("MUXRT_JSON_INCLUDE", "/usr/include"))
    subprocess.run([*compiler, "-shared", "-Xcompiler=-fPIC", "--cudart", "none",
                    "-L", lib, "-Xlinker", "-l:libcudart.so.13",
                    "-I", ROOT / "src/platform/native/include",
                    ROOT / "tests/fixtures/step_program/batch.cu", "-o", so], check=True)
    model.write_bytes(b"fixture")
    write_program(root / "program", so, model, 8)
    return exe, model


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe, model = build_package(root)
        verify(exe, root, model)
    print("native CUDA step batch: shared slots, mixed phases, sampling and retirement passed")


if __name__ == "__main__":
    main()
