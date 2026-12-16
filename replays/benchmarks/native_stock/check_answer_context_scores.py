"""Compare greedy winners on shared answer prefixes against solo free generation."""
from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path

from answer_context import select
from check_answer_likelihood import metrics
from check_client_burst import read
from decode_likelihood import seeded_answers
from staggered_panel import schedule_digest


def audit(root, model, seed):
    queries, configs = select(root, model, seed)
    panel = seeded_answers(model, seed)
    limits = [len(answer) for *_, answer in panel]
    vocab = json.loads((model/"config.json").read_text())["vocab_size"]
    runs = {}
    ties = {}
    for engine, config in configs.items():
        data = read(root, "score-"+engine)
        keys = ["files", "gpu"]
        if engine == "muxrt":
            keys.extend(["layout", "bf16_reduction", "plugin", "sessions", "context"])
            if len(data["graphs"]) != sum(limits):
                raise ValueError("missing graph receipts")
        else:
            keys.append("version")
            ties = dict(data["ties"])
            if len(ties) != len(data["ties"]):
                raise ValueError("duplicate tie record")
            if not data["trace"] or data["runtime"] != dict(config["runtime"], max_tokens=limits):
                raise ValueError("unexpected external scoring mode")
        if any(data[k] != config[k] for k in keys) or data["schedule"] != schedule_digest(panel):
            raise ValueError("incompatible score run")
        rows = runs[engine] = data["rows"]
        for target, (winner, actual, loss, best) in zip(
                (t for *_, answer in panel for t in answer), rows, strict=True):
            if (actual != target or not 0 <= winner < vocab or not isfinite(loss)
                    or not 0 <= best <= loss or (winner == target and loss != best)):
                raise ValueError("invalid target score")
        print(engine, metrics(rows))
        context = read(root, "context-"+engine)
        if context["replay"] != schedule_digest([q[2] for q in queries]):
            raise ValueError("unexpected free replay")
        solo = {task["id"]: outputs[pos] for (task, group, _, pos), outputs
                in zip(queries, context["outputs"], strict=True) if group == "solo"}
        offset = 0
        for _, _, key, _, answer in panel:
            if key in solo:
                for j, target in enumerate(answer):
                    winner, _, loss, best = rows[offset+j]
                    if winner != solo[key][j]:
                        raise ValueError("probe diverges from solo generation on a shared prefix")
                    if winner != target or j == 0:
                        print(engine, key, j, "winner", winner, "target", target, "gap", loss-best)
                    if winner != target:
                        break
            offset += len(answer)
    positions = [(key, j) for _, _, key, _, answer in panel for j in range(len(answer))]
    for i, ids in ties.items():
        if (not 0 <= i < len(positions) or len(ids) < 2 or ids != sorted(set(ids))
                or not 0 <= ids[0] <= ids[-1] < vocab or runs["vllm"][i][0] != ids[0]):
            raise ValueError("invalid external tie record")
    for i, (native, stock) in enumerate(zip(runs["muxrt"], runs["vllm"], strict=True)):
        if native[0] != stock[0]:
            print("changed winner", i, *positions[i], "native", native[0],
                  "native gap to target", native[2]-native[3], "external", stock[0],
                  "external ties", ties.get(i, []))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    audit(**vars(parser.parse_args()))
