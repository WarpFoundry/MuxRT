"""Compare native workers with identical BF16 packages, including the warm SDK path."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from .graph_baseline import digest, LENGTHS, run as monitor
from .graph_checkpoint import run
from .graph_gates import paired_timings, session


def compare(host, folders, length):
    for name in ("MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "CUDA_INJECTION64_PATH"):
        os.environ.pop(name, None)
    control = folders["baseline"]
    files = ("muxrt_model.json", "weights.bin")
    identity = {file: digest(control/"package"/file) for file in files}
    if any(digest(folders["candidate"]/"package"/file) != identity[file] for file in files):
        raise ValueError("expected identical manifests and weights")
    prompt = list(range(length))
    case = [(prompt[:1], prompt[1:]+[0], None)]
    memory, workers = {}, {}
    reference = None
    for name, folder in folders.items():
        workers[name] = digest(folder/"package/worker")
        logits = run(host, folder, case, trace=True)[0]
        if reference is not None:
            torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        reference = logits
        # Sample each worker in its own process group before starting both for paired timing.
        measured = monitor(SimpleNamespace(host=host, folder=folder), "muxrt",
                           [(length, prompt)]*(2*len(LENGTHS)+4), str(folder/"cache"))
        memory[name] = {k: measured[k] for k in ("peak_mib", "warm_peak_mib")}
    with ExitStack() as stack:
        sessions = {name: session(stack, host, folder) for name, folder in folders.items()}
        generated, medians, samples = paired_timings(sessions, prompt)
    return dict(files_sha256=identity, workers_sha256=workers, prompt=prompt,
                generated=generated, aligned_logits=list(reference.shape), max_absolute_error=0,
                memory=memory, medians_ms=medians, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "baseline", "candidate"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(compare(args.host, dict(baseline=args.baseline, candidate=args.candidate),
                             args.prompt_tokens), indent=2))
