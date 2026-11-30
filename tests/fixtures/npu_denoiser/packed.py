"""Expose the regression denoiser as a package accepting packed FP32 coordinate pairs."""

import struct

from runtime.extension import PlanInputMismatch

from .muxrt_model import load_model as load_sampler


class PackedSampler:
    def __init__(self, context):
        self.single = "provider" in context
        self.sampler = load_sampler(context)
        self.load_report = self.sampler.load_report

    def open(self, task, data):
        blob = bytes.fromhex(data)
        if not blob or len(blob) % 8:
            raise ValueError("expected complete FP32 coordinate pairs")
        count = len(blob) // 8
        limit = 1 if self.single else 4
        if count > limit:
            raise PlanInputMismatch(
                f"{count} coordinate pairs exceed this plan's limit of {limit}"
            )
        return [
            self.sampler.open(task, {"noise": xy})
            for xy in struct.iter_unpack("<ff", blob)
        ]

    def step(self, states):
        rows = (
            [self.sampler.step(states[0])]
            if self.single
            else self.sampler.advance(states)
        )
        progress = {
            "phase": "denoise",
            "work": {"unit": "noise_steps", "count": len(rows)},
        }
        if "output" in rows[0]:
            progress["output"] = [row["output"]["latent"] for row in rows]
        return progress


load = PackedSampler
