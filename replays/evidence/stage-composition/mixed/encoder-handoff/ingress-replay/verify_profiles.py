"""Recalculate the speech and embedding crossover from four-model service receipts."""

import argparse
import gzip
import json
from pathlib import Path

from tests.benchmarks.decoder_contention.coincident_report import compare, tail_arrival


def crossover(starts):
    order = ("control", "both", "cls", "split", "split", "cls", "both", "control")
    groups = {arm: [] for arm in order}
    for run, arm in zip(starts, order, strict=True):
        groups[arm].append(run)
    control = starts[0]
    generation, speech, embedding, decision = control["plans"]
    split_speech = groups["split"][0]["plans"][1]
    cls_embedding = groups["cls"][0]["plans"][2]
    assert split_speech != speech and cls_embedding != embedding
    for arm, runs in groups.items():
        expected = [
            generation,
            split_speech if arm in ("split", "both") else speech,
            cls_embedding if arm in ("cls", "both") else embedding,
            decision,
        ]
        for run in runs:
            assert run["plans"] == expected, f"{arm} changed an uncontrolled package revision"
            assert run["controller_sha256"] == control["controller_sha256"]
            for plan in expected:
                first = next(row for row in starts if plan in row["plans"])
                assert run["stage_bindings"].get(plan) == first["stage_bindings"].get(plan)
    result = compare(groups, control)
    result.update(order=order, controller_sha256=control["controller_sha256"],
                  embedding_input_sha256=control["embedding_input_sha256"])
    for arm, group in result["groups"].items():
        group["tail"] = {role: tail_arrival(groups[arm], role) for role in group["pooled"]["requests"]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    with gzip.open(parser.parse_args().archive, "rt") as source:
        print(json.dumps(crossover(json.load(source)), indent=2))
