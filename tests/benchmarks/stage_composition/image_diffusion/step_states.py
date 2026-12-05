"""Compare every intermediate image for all admitted schedule lengths."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from providers import graph_forward, graph_step, table_step
from runner import Sampler


@torch.inference_mode()
def audit(checkpoint, provider):
    original = Sampler(checkpoint, {"denoise": {"forward": graph_forward}})
    original.bind_stages({"denoise": {"forward": "cuda.graph"}})
    factory = {"cuda.ddim-step": graph_step, "cuda.ddim-time-table": table_step}[provider]
    bound = Sampler(checkpoint, {"denoise": {"advance": factory}})
    bound.bind_stages({"denoise": {"advance": provider}})
    rows = []
    for short in range(1, 26):
        sessions = []
        for length in (short, 51 - short):
            request = {"steps": length, "seed": 73 + length}
            states = []
            for sampler in (original, bound):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                state = sampler.open("sample", request)
                torch.cuda.synchronize()
                states.append((state, (perf_counter_ns() - start) / 1000))
            (control, control_open), (active, active_open) = states
            assert torch.equal(control.image, active.image)
            row = dict(length=length, checked_steps=0, original_open_us=control_open, prepared_open_us=active_open)
            rows.append(row)
            sessions.append((control, active, row))
        while any(row["checked_steps"] < row["length"] for _, _, row in sessions):
            for control, active, row in sessions:
                if active.index == row["length"]:
                    continue
                first = original.step(control)
                second = bound.step(active)
                assert first == second and torch.equal(control.image, active.image), (row["length"], active.index)
                row["checked_steps"] += 1
    assert sum(row["checked_steps"] for row in rows) == 1275
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--provider", default="cuda.ddim-step")
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.checkpoint, args.provider), indent=2) + "\n")
