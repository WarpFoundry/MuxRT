"""Exercise optional CUDA graphs, mixed placement and speculative verification on a real checkpoint."""

import argparse
import gc
import json
from pathlib import Path
import sys
from tests.harness.model_sources import load_qwen_sources
import tempfile

import torch
from safetensors.torch import save_file

root = Path(__file__).resolve().parents[2]
model_sources = load_qwen_sources()
sys.path.insert(0, str(root / "src/plugins/common/memory"))
from runner import Instance
from engram import Engram


def check_memory(device):
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        save_file({"table": torch.arange(34).reshape(17, 2).float() / 16}, d / "table")
        save_file({"ids": torch.arange(20)}, d / "index")
        save_file({"gate": torch.eye(2), "value": torch.eye(2)}, d / "gate")
        m = dict(
            format="muxrt-ngram-gate-v1",
            index="index",
            layers=[
                dict(
                    layer=0,
                    order=3,
                    hash_base=7,
                    table="table",
                    projection="gate",
                    cache_rows=2,
                )
            ],
        )
        (d / "config").write_text(json.dumps(m))
        e = Engram(d / "config", [device])
        ids = [4, 3, 2, 4, 1]
        x = torch.ones((len(ids), 2), device=device)

        def run(tokens, h):
            t, h = e.prepare(tokens, h)
            return e.apply(0, x[: len(tokens)], t[0]), h

        all_rows, _ = run(ids, [])
        a, h = run(ids[:2], [])
        b, _ = run(ids[2:], h)
        torch.testing.assert_close(torch.cat([a, b]), all_rows)
        assert len(e.layers[0][0].cache) <= 2 and not torch.equal(all_rows, x)


def run(path, device, options):
    worker = Instance(
        dict(
            options=dict(
                weights=str(path),
                library=str(model_sources / "build/muxrt_native.so"),
                keep_mib=2200,
            )
            | options,
            compute=[device + ":0"]
            + (
                ["cpu:0"]
                if device != "cpu" and "cpu" in options.get("placement", [])
                else []
            ),
            tasks=["chat"],
            chunk=16,
            context=256,
        )
    )
    worker.open(
        dict(
            id="a",
            task="chat",
            input=dict(
                messages=[
                    dict(
                        role="user",
                        content="Copy exactly: " + "red blue green gold " * 16,
                    )
                ],
                max_tokens=32,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
    )
    while True:
        r = worker.tick("a")
        if r["output"] is not None:
            break
    result = dict(
        tokens=r["output"]["token_ids"], transfer_bytes=worker.graph.transfer_bytes
    )
    if worker.verifier:
        result.update(
            proposed=worker.verifier.proposed, accepted=worker.verifier.accepted
        )
    if worker.graph.weights.graphs:
        result["replays"] = worker.graph.weights.graphs.replays
    del worker
    gc.collect()
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    args = p.parse_args()
    path = args.model.resolve()
    base = run(path, "cuda", {})
    special = run(
        path,
        "cuda",
        dict(
            draft=dict(path=str(root / "src/plugins/llm/decoding/ngram.py")),
            cuda_graph_buckets=[1, 2, 4, 8],
        ),
    )
    assert (
        special["tokens"] == base["tokens"]
        and special["accepted"] > 0
        and special["replays"] > 0
    ), (base, special)
    layers = len(
        json.loads((path / "config.json").read_text())["text_config"]["layer_types"]
    )
    mixed = run(
        path,
        "cuda",
        dict(
            placement=["cpu"] + ["cuda"] * (layers - 1),
            keep_mib={"cpu": 300, "cuda": 2200},
        ),
    )
    assert mixed["transfer_bytes"] > 0
    for device in ("cpu", "cuda"):
        check_memory(device)
    print(
        json.dumps(
            dict(
                cuda=base,
                draft_graph=special,
                mixed=mixed,
                mixed_equal=mixed["tokens"] == base["tokens"],
                memory_fixture=["cpu", "cuda"],
            ),
            indent=2,
        )
    )
