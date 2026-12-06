"""Time a release's first safe prefill boundary when an urgent peer is waiting."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import torch

from .composed_prefill_states import cooperation, load_decoder


def measure(package, reference, repeats, *, attention_handoff=False):
    decoder, selected, spec = load_decoder(package)
    with gzip.open(reference, "rt") as stream:
        ids = json.loads(next(stream))["input_ids"][0]
    cases = [ids, list(reversed(ids)), ids[:-1]]
    graph_lengths = spec["options"]["prefill_graph_tokens"] if attention_handoff else []
    boundaries = [("prefill_attention", 0) if len(tokens) in graph_lengths else ("prefill_layers", 1)
                  for tokens in cases]
    samples = [[] for _ in cases]
    with NamedTemporaryFile() as page, torch.inference_mode():
        page.write(bytes([1]))
        page.flush()
        os.environ["MUXRT_WORKER_YIELD_PAGE"] = page.name
        cooperation.attach()
        for iteration in range(-4, repeats):
            for i, tokens in enumerate(cases):
                state = decoder.open("rsi-generate", dict(input_ids=[tokens], output_tokens=4))
                torch.cuda.synchronize()
                start = perf_counter_ns()
                reply = decoder.step_with_budget(state, 60000)
                elapsed = perf_counter_ns() - start
                assert (reply["phase"], state.prefill_cursor.layer) == boundaries[i]
                if iteration >= 0:
                    samples[i].append(elapsed / 1000)
    return dict(turn_us=samples, lengths=list(map(len, cases)), selected=selected,
                boundaries=boundaries, allocator=torch.cuda.get_allocator_backend())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "reference", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--attention-handoff", action="store_true",
                        help="expect the first attention boundary for captured lengths")
    args = parser.parse_args()
    result = measure(args.package.resolve(), args.reference, args.repeats, attention_handoff=args.attention_handoff)
    args.output.write_text(json.dumps(result) + "\n")
