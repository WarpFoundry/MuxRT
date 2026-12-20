"""Compare unmodified and cache-bound projections through warm SDK processes."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .graph_gates import paired_timings, session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "cache"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    graph = json.loads((args.folder/"package/muxrt_model.json").read_text())["targets"]["cuda"]["worker_options"]["graph"]
    length = graph["prefix"]["prefill_rows"]
    prompt = list(range(length))
    if length+16 > graph["nodes"][0]["shape"][0]:
        parser.error("insufficient capacity for a complete prompt block and 16 decode steps")
    job = dict(model="graph", task="forward", id="bindings", trace=True,
               input=dict(token_ids=prompt, max_new_tokens=17))
    env = dict(os.environ, MUXRT_CACHE=str(args.cache), MUXRT_GRAPH_TUNING="reuse",
               MUXRT_MEASURE_WORKER_STEPS="bindings")
    row = json.loads(subprocess.check_output([args.host, "run", args.folder/"deploy.json"],
                     env=env, text=True, input=json.dumps(job)+"\n", timeout=120))
    choices = [op for step in row["trace"] for op in step["resources"]["operators"] if "selection" in op]
    if not choices or not all(op["selection"] == "restored" for op in choices) or not any(
            op["candidate"] for op in choices):
        raise ValueError("expected a fully restored cache with a changed binding")
    with ExitStack() as stack:
        sessions = {name: session(stack, args.host, args.folder, cache)
                    for name, cache in [("default", None), ("reuse", args.cache)]}
        generated, medians, samples = paired_timings(sessions, prompt)
    assert generated == row["ok"]["token_ids"]
    mapping = json.loads((args.folder/"mapping.json").read_bytes())
    print(json.dumps(dict(graph_sha256=mapping["graph_sha256"], weights_sha256=mapping["weights_sha256"],
        worker_sha256=hashlib.sha256((args.folder/"package/worker").read_bytes()).hexdigest(),
        prompt_tokens=length, generated=generated, medians_ms=medians, samples=samples), indent=2))


if __name__ == "__main__":
    main()
