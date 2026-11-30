"""Separate template time, synchronized prefill, decode and wall time for a fixed native generation request."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src/plugins/models/qwen"))
from runner import Instance


def measure(base, variant):
    start = perf_counter()
    options = dict(
        weights=str(base), library=str(root / "build/muxrt_native.so"), keep_mib=9500
    )
    if variant:
        options["variant"] = str(variant)
    worker = Instance(
        dict(compute=["cuda:0"], context=512, chunk=32, tasks=["chat"], options=options)
    )
    setup = perf_counter() - start
    rows = []
    for run in range(4):
        start = perf_counter()
        worker.open(
            dict(
                id="sample",
                task="chat",
                input=dict(
                    messages=[
                        dict(
                            role="user",
                            content="Copy this sequence exactly: red blue green gold red blue green gold red blue green gold.",
                        )
                    ],
                    chat_template_kwargs={"enable_thinking": False},
                    max_tokens=12,
                ),
            )
        )
        render = perf_counter() - start
        phases = {"prefill": 0.0, "decode": 0.0}
        while True:
            tick = perf_counter()
            value = worker.tick("sample")
            phases[value["phase"]] += perf_counter() - tick
            if value["output"] is not None:
                break
        rows.append(
            dict(
                run=run,
                render_s=render,
                wall_s=perf_counter() - start,
                phases_s=phases,
                output=value["output"],
            )
        )
        del worker.sessions["sample"]
    return dict(
        setup_s=setup,
        first_request=rows[0],
        warm=rows[1:],
        gpu_peak_mib=worker.torch.cuda.max_memory_allocated() / 1048576,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--variant", type=Path)
    a = p.parse_args()
    print(json.dumps(measure(a.base, a.variant), indent=2))
