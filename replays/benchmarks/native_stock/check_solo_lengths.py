"""Audit serial prompt lengths without pooling away a regression at one size."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from check_client_burst import compare, measure_stream, read
from check_four import ROOT, SEED, measure
from check_four_refresh import WORKER, scoring
from staggered_panel import burst_panel, four_panel


def audit(root, model, mode):
    passed = compare(root, model, mode, SEED, stream=True, width=1)
    groups = four_panel(model, SEED)
    panel = burst_panel(groups, 1)
    names, successes = scoring(model)

    def four_outputs(folder, engine):
        report = read(folder, mode+"-"+engine)
        return measure(groups, report["trials"], engine == "native")[1]

    history = set()
    for folder in ROOT, ROOT/"reverse", root.parent, root.parent/"reverse":
        history.update(successes(four_outputs(folder, "vllm")))
    reference = four_outputs(root.parent, "native")
    async_run = read(root.parent, mode+"-native")
    stock = read(root.parent, mode+"-vllm")
    by_size = defaultdict(list)
    for i, ((tokens, _),) in enumerate(panel):
        by_size[len(tokens)].append(i)
    if len(by_size) != 8 or any(len(indices) != 8 for indices in by_size.values()):
        raise ValueError("changed length distribution")
    prior = {}
    for tag in mode, mode+"-reverse":
        results = []
        for engine in "vllm", "muxrt":
            report = read(root, tag+"-"+engine)
            if engine == "muxrt":
                if report["worker"] != WORKER or any(report[k] != async_run[k] for k in
                        ("worker", "plugin", "layout", "version", "bf16_reduction", "gpu", "files")):
                    raise ValueError("native build or settings differ from asynchronous control")
            elif any(report[k] != stock[k] for k in ("version", "runtime", "gpu", "files")):
                raise ValueError("vLLM settings differ from asynchronous control")
            _, costs, output, early = measure_stream(panel, report["trials"], 1)
            if early or any(row[-1] != 63 for row in costs):
                raise ValueError("expected 63 decode tokens per request")
            previous = prior.setdefault(engine, output)
            print(tag, engine, "changed streams between orders",
                  sum(a != b for a, b in zip(output, previous, strict=True)))
            passed &= successes(previous) == successes(output)
            results.append((costs, successes(output), output))
        (base, required, stock_output), (native, actual, output) = results
        print(tag, "between engines different first tokens",
              sum(a[0] != b[0] for a, b in zip(stock_output, output, strict=True)),
              "different token positions",
              sum(x != y for a, b in zip(stock_output, output, strict=True)
                  for x, y in zip(a, b, strict=True)))
        changed = [name for name, a, b in zip(names, reference, output, strict=True) if a != b]
        passed &= successes(reference) <= actual
        print(tag, "vs four-way native changed streams", changed,
              "historical four-way vLLM successes missing in solo", sorted(history-actual))
        for length, ids in sorted(by_size.items()):
            gains = [round(100*(sum(base[i][k] for i in ids)/sum(native[i][k] for i in ids)-1), 2)
                     for k in range(3)]
            subset = {names[i] for i in ids}
            print(tag, length, gains, len(subset & actual), len(subset & required),
                  "lost", sorted((subset & required)-actual))
            passed &= all(sum(native[i][k] for i in ids) < sum(base[i][k] for i in ids)
                          for k in (0, 1))
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    raise SystemExit(0 if audit(**vars(parser.parse_args())) else 1)
