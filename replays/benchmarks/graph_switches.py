"""Measure a single deployment with one SDK process and two identical SDK processes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

from builders.graph.batch import inspect_decoder
from builders.graph.device import hardware
from .graph_baseline import digest
from .graph_gates import paired_timings, session


def capture(host, folder, lengths, start):
    if not lengths or min(lengths) < 1 or len(set(lengths)) != len(lengths) or start < 0:
        raise ValueError("invalid control prompts")
    width, info, manifest = inspect_decoder(folder, max(lengths))
    vocab = manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"][-1]["shape"][1]
    if width != 1 or start+max(lengths) > vocab:
        raise ValueError("expected single-stream decoder and valid prompt IDs")
    reports = {}
    with ExitStack() as stack:
        left = session(stack, host, folder)
        right = session(stack, host, folder)
        for i, length in enumerate(lengths):
            prompt = list(range(start, start+length))
            # Keep both processes resident even when one handles both slots.
            controls = [("single", left), ("dual", right)]
            panel = {}
            for name, second in controls[::-1] if i % 2 else controls:
                ids, _, samples = paired_timings(dict(baseline=left, candidate=second), prompt, repeat=True)
                if panel.setdefault("ids", ids) != ids:
                    raise ValueError("control changed generation")
                panel[name] = samples
            reports[length] = panel
    return dict(task="decoder-switch-control", hardware=hardware(host), host_sha256=digest(host),
                sdk_sha256=digest(host.parent/"examples/stream_input"), token_start=start,
                manifest_sha256=digest(folder/"package/muxrt_model.json"), reports=reports, **info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("lengths", type=int, nargs="+")
    parser.add_argument("--token-start", type=int, default=0)
    args = parser.parse_args()
    for key in ("MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "CUDA_INJECTION64_PATH"):
        os.environ.pop(key, None)
    print(json.dumps(capture(args.host, args.folder, args.lengths, args.token_start), indent=2, allow_nan=False))
