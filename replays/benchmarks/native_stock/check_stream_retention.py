"""Audit matched streaming pairs against the union of four-way reference successes."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_client_burst import compare, measure_stream, read
from check_four import DIGEST, ROOT, SEED, measure
from check_four_refresh import scoring
from staggered_panel import four_panel, schedule_digest


def missing_successes(previous, current, native):
    """Every native order must retain successes from every reference order."""
    required = set().union(*previous, *current)
    return [required - solved for solved in native]


def visible(tokens, stops):
    return tokens[:next((i for i, token in enumerate(tokens) if token in stops), len(tokens))]


def audit(root, model, mode):
    # Includes current checkpoint hashes, precision, runtime, GPU, token
    # budget, per-order score and strict client throughput in both phases.
    passed = compare(root, model, mode, SEED, stream=True)
    panel = four_panel(model, SEED)
    if schedule_digest(panel) != DIGEST:
        raise ValueError("different four-way prompts")
    names, successes = scoring(model)
    tags = (mode, mode + "-reverse")
    reference = read(root, mode + "-vllm")
    del reference["trials"]
    historical = []
    for folder in (ROOT, ROOT/"reverse", ROOT/"refresh", ROOT/"refresh/reverse"):
        run = read(folder, mode + "-vllm")
        trials = run.pop("trials")
        expected = dict(reference, cap=2048, chunked=True)
        del expected["seed"], expected["engine"]
        if run != expected:
            raise ValueError(f"asynchronous reference changed in {folder}")
        # Only use the earlier clocks for validating these archived trials.
        _, output, _ = measure(panel, trials, False)
        historical.append(successes(output))

    previous = read(ROOT/"refresh", mode+"-native")
    if any(previous[k] != reference[k] for k in ("schedule", "files", "gpu")):
        raise ValueError("native control changed")
    _, prior_output, _ = measure(panel, previous["trials"], True)
    historical.append(successes(prior_output))
    stops = set(json.loads((model/"generation_config.json").read_text())["eos_token_id"])
    current, native = [], []
    for tag in tags:
        archived = read(ROOT/"client/stream", tag + "-vllm")
        trials = archived.pop("trials")
        if archived != reference:
            raise ValueError("streaming reference changed")
        historical.append(successes(measure_stream(panel, trials)[2]))
        stock, mux = [measure_stream(panel, read(root, tag + "-" + e)["trials"])[2]
                      for e in ("vllm", "muxrt")]
        current.append(successes(stock))
        native.append(successes(mux))
        changed = [(name, a, b) for name, a, b in zip(names, stock, mux, strict=True) if a != b]
        print(tag, "changed native streams since refresh",
              sum(a != b for a, b in zip(prior_output, mux, strict=True)))
        print(tag, "different sequences", len(changed), "before stop",
              sum(visible(a, stops) != visible(b, stops) for _, a, b in changed),
              "different first tokens",
              [name for name, a, b in changed if a[0] != b[0]])
    losses = missing_successes(historical, current, native)
    for tag, lost in zip(tags, losses, strict=True):
        print(tag, "missing from reference union", sorted(lost))
    return passed and not any(losses)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    raise SystemExit(0 if audit(**vars(parser.parse_args())) else 1)
