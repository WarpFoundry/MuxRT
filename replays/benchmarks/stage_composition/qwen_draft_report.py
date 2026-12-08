"""Audit packed draft profiles against service traces and their frozen references."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from replays.benchmarks.decoder_contention.coincident_report import compare
from replays.benchmarks.decoder_contention.stream_report import summarize as stream_summary
from tests.harness.service import ROOT

EVIDENCE = ROOT / "replays/evidence"


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(row) for row in stream]


def compare_panel(rows, reference, *, check_recorded=True):
    matched = 0
    differing = []
    for row, ref in zip(rows, reference, strict=True):
        assert all(row[k] == ref[k] for k in ("id", "repeat", "input_ids"))
        expected = ref["token_ids"][0]
        actual = row["token_ids"]
        if actual == expected:
            if check_recorded:
                assert "first_token_difference" not in row
            matched += 1
        else:
            position = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                            min(len(expected), len(actual)))
            differing.append(dict(id=row["id"], repeat=row["repeat"], position=position))
            if check_recorded and "first_token_difference" in row:
                assert row["first_token_difference"] == dict(differing[-1], expected=expected[position:position + 1],
                                                             actual=actual[position:position + 1])
    return dict(requests=len(rows), matched=matched, differing=differing,
                request_tok_s=sum(len(row["token_ids"]) for row in rows) / sum(row["elapsed_s"] for row in rows))


def costs(runs):
    workers, overhead, queue = [], [], []
    proposed = accepted = rounds = 0
    for run in runs:
        for row in run["peers"]:
            if row["role"] != "generation":
                continue
            turns = row["generation_turns"]
            busy = sum(t["finish_us"] - t["dispatch_us"] for t in turns) / 1000
            worker_ms = sum(t["worker_us"] for t in turns) / 1000
            workers.append(worker_ms)
            overhead.append(busy - worker_ms)
            queue.append(row["elapsed_ms"] - busy)
            if stats := row.get("verification"):
                proposed += stats["proposed_tokens"]
                accepted += stats["accepted_tokens"]
                rounds += stats["verification_steps"]
    result = dict(requests=len(workers), worker_ms=median(workers),
                  dispatch_minus_worker_ms=median(overhead), elapsed_outside_dispatch_ms=median(queue))
    if rounds:
        result.update(proposed=proposed, accepted=accepted, verifier_rounds=rounds)
    return result


def report(archive):
    with gzip.open(archive, "rt") as stream:
        raw = json.load(stream)
    with gzip.open(EVIDENCE / "stage-composition/mixed/coincident/current.json.gz", "rt") as stream:
        frozen = json.load(stream)[0]
    output = {}
    for series, groups in raw["coincident"].items():
        normalized = {}
        for arm, runs in groups.items():
            for run in runs:
                assert run["profile"] == raw["profiles"][arm]
                plan, = (p for p in run["stage_bindings"] if p.startswith("Qwen3.5-"))
                assert plan.endswith("@profile=" + run["profile"])
                binding = run["stage_bindings"][plan]
                assert ("prefill" in binding) == (arm != "whole")
                if "int4" in run["profile"]:
                    assert binding["decode"] == {"proposal_head": "qwen35.int4-vocabulary"}
                else:
                    assert "decode" not in binding
            # Compare the actual fixed grants and outputs across these explicitly different profiles.
            normalized[arm] = [dict(r, profile=frozen["profile"]) for r in runs]
        checked = compare(normalized, frozen)
        output[series] = {arm: dict(**result["pooled"], cost_medians=costs(groups[arm]))
                          for arm, result in checked["groups"].items()}
    output["paced"] = {}
    for arm, runs in raw["paced"].items():
        for r in runs:
            assert r["profile"] == raw["profiles"][arm]
            assert r["all_peers_match_isolated"] and r["cancellation_checked"] and r["fixed_grants_unchanged"]
            for k in ("final_tokens", "partials", "audio_sha256", "reservations", "response_target_ms"):
                assert r[k] == frozen[k]
        output["paced"][arm] = stream_summary(runs, frozen["response_target_ms"])
    output["panels"] = {}
    for key, rows in raw["panels"].items():
        group, _ = key.split("-")
        if group in ("holdout", "confirmation"):
            path = EVIDENCE / "stage-composition/quantized-and-mtp/08b-service" / group / "int8-reference.jsonl.gz"
        elif group == "int4w3":
            path = EVIDENCE / "speculative-decode/qwen35-08b/short/resident_width3.jsonl.gz"
        else:
            path = EVIDENCE / f"mtp-decode/qwen35-08b/muxrt_width2_{group}.jsonl.gz"
        ref = read_rows(path)
        output["panels"][key] = compare_panel(rows, ref)
        if group.startswith("int") or key.endswith("-base"):
            assert output["panels"][key]["matched"] == len(ref), key
        output["panels"][key]["reference_tok_s"] = sum(len(r["token_ids"][0]) for r in ref) / sum(r["elapsed_s"] for r in ref)
        if group in ("confirmation", "holdout"):
            for reference_name in ("ar-reference", "sglang"):
                other = read_rows(path.with_name(reference_name + ".jsonl.gz"))
                output["panels"][key][reference_name + "_exact"] = compare_panel(
                    rows, other, check_recorded=False)["matched"]
    width2_original = read_rows(EVIDENCE / "mtp-decode/qwen35-08b/muxrt_width2_int4.jsonl.gz")
    output["archived_int4_vs_int8"] = compare_panel(
        [dict(r, token_ids=r["token_ids"][0]) for r in width2_original],
        read_rows(EVIDENCE / "mtp-decode/qwen35-08b/muxrt_width2_int8.jsonl.gz"))
    control = raw["fidelity"]["base"]
    for arm, replay in raw["fidelity"].items():
        assert replay["grant"] == control["grant"]
        assert replay["outputs"] == control["outputs"], arm
    score = control["outputs"]["distribution"]
    assert len(score["rows"]) == 8 and all(len(r["ids"]) == 128 for r in score["rows"])
    output["fidelity"] = dict(arms=list(raw["fidelity"]), exact=list(control["outputs"]),
                              score_positions=len(score["rows"]), top_k=128)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(report(parser.parse_args().archive), indent=2))
