"""Benchmark entrypoint that holds an encoder until a foreground request is admitted."""

import os
from pathlib import Path
from time import monotonic, sleep

from whisper_stage_worker import load_staged
from worker import serve


def load(plan):
    backend = load_staged(plan)
    bind = backend.bind_stages
    barrier = Path(os.environ["MUXRT_TEST_ENCODER_GATE"])

    def bind_with_gate(selected):
        receipt = bind(selected)
        model = backend.model
        name = "encode_turns" if hasattr(model, "encode_turns") else "encode"
        original = getattr(model, name)

        def gated(*args):
            if (barrier / "armed").exists():
                (barrier / "entered").touch()
                deadline = monotonic() + 15
                while not (barrier / "admitted").exists():
                    if monotonic() >= deadline:
                        raise TimeoutError("foreground was not admitted")
                    sleep(0.001)
            return original(*args)

        setattr(model, name, gated)
        return receipt

    backend.bind_stages = bind_with_gate
    return backend


if __name__ == "__main__":
    serve(load)
