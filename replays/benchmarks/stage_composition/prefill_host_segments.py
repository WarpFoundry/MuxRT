"""Sample host dispatch timestamps within the interactive Qwen first-layer handoff."""

import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, sleep

import torch

from .composed_prefill_states import cooperation, load_decoder


def sample(package, reference, idle_ms, pairs):
    decoder, _, _ = load_decoder(package)
    with gzip.open(reference, "rt") as stream:
        ids = json.loads(next(stream))["input_ids"][0]
    layer = decoder.body.layers[0]
    attention = layer.linear_attn
    modules = [("embedding", decoder.body.embed_tokens), ("input_norm", layer.input_layernorm),
               ("linear_attention", attention), *attention.named_children()]
    traces = []

    def marker(label):
        def record(*args):
            marks.append((label, perf_counter_ns()))
        return record

    with NamedTemporaryFile() as page, torch.inference_mode(), ExitStack() as hooks:
        page.write(bytes([1]))
        page.flush()
        os.environ["MUXRT_WORKER_YIELD_PAGE"] = page.name
        cooperation.attach()
        for name, module in modules:
            hooks.callback(module.register_forward_pre_hook(marker(name + ".enter")).remove)
            hooks.callback(module.register_forward_hook(marker(name + ".exit")).remove)
        for step in range(1 + 2 * pairs):
            gap = idle_ms if step % 2 else 0
            if gap:
                sleep(gap / 1000)
            marks = []
            marker("open")()
            state = decoder.open("rsi-generate", dict(input_ids=[ids], output_tokens=4))
            marker("step")()
            reply = decoder.step_with_budget(state, 60000)
            marker("handoff")()
            assert reply["phase"] == "prefill_layers" and state.prefill_cursor.layer == 1
            traces.append(dict(gap_ms=gap, marks_us={name: (stamp - marks[0][1]) / 1000 for name, stamp in marks}))
    return dict(length=len(ids), traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "reference", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--idle-ms", type=int, default=1600)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs <= 0 or args.idle_ms < 0:
        parser.error("pairs must be positive and idle time nonnegative")
    args.output.write_text(json.dumps(sample(args.package.resolve(), args.reference, args.idle_ms, args.pairs)) + "\n")
