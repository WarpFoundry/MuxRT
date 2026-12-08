"""Recompute the Qwen mixed-traffic and solo panel results from service receipts."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from replays.benchmarks.decoder_contention.coincident_report import compare
from replays.benchmarks.decoder_contention.stream_report import summarize as stream_summary
from tests.harness.service import ROOT


def report(archive):
    with gzip.open(archive, "rt") as src:
        raw = json.load(src)
    evidence = ROOT / "replays/evidence/stage-composition"
    with gzip.open(evidence / "mixed/coincident/current.json.gz", "rt") as src:
        reference = json.load(src)[0]
    arms = {"old": "whole", "layer": "four_layers", "pair": "two_layers",
            "longturn": "two_layers_eight_rounds", "confirmed": "load_bound"}
    mixed = raw["mixed"]
    groups = {name: [r for run, r in mixed.items() if run.rsplit("-", 1)[0] == prefix]
              for prefix, name in arms.items()}
    result = compare(groups, reference)
    primary = {"whole": [mixed[f"old-{n}"] for n in (7, 8)],
               "load_bound": [mixed[f"confirmed-{n}"] for n in (1, 2)]}
    result["final_crossover"] = compare(primary, reference)["groups"]
    result["prefill_turns"] = {}
    for name, runs in groups.items():
        peers = [p for r in runs for p in r["peers"] if p["role"] == "generation" and "prefill_turns" in p]
        result["prefill_turns"][name] = dict(traced=len(peers),
            resumed=sum(len(p["prefill_turns"]) > 1 for p in peers),
            longest_prefill_dispatch_ms=max((t["finish_us"] - t["dispatch_us"]) / 1000
                for p in peers for t in p["prefill_turns"]))
    result["paced"] = {}
    for arm, runs in raw["paced"].items():
        for r in runs:
            for key in ("slice_ms", "reservations", "response_target_ms", "partials", "final_tokens",
                        "audio_sha256", "generated_tokens_per_request"):
                assert r[key] == reference[key], key
            assert r["all_peers_match_isolated"] and r["final_tokens_match_one_shot"]
            assert r["cancellation_checked"] and r["fixed_grants_unchanged"]
            expected = [(p["role"], p["due_s"]) for p in raw["paced"]["old"][0]["peers"]]
            assert [(p["role"], p["due_s"]) for p in r["peers"]] == expected
        result["paced"][arms[arm]] = stream_summary(runs, reference["response_target_ms"])
    for arm, runs in groups.items():
        for run in runs:
            stages = [s["prefill"] for s in run["stage_bindings"].values() if "prefill" in s]
            assert stages == ([] if arm == "whole" else [{"forward": "qwen35.layer-turn"}])
    assert raw["fidelity"]["final-fidelity"]["unbound_single_turn"]
    result["solo"] = {}
    for panel in ("confirmation", "holdout"):
        base = evidence / "quantized-and-mtp/08b-service" / panel
        with gzip.open(base / "int8-reference.jsonl.gz", "rt") as src:
            reference_rows = [json.loads(line) for line in src]
        result["solo"][panel] = {"previous": json.loads((base / "summary.json").read_text())["int8"]}
        for arm in ("old", "longturn", "confirmed"):
            rows = raw["solo"][f"{panel}-{arm}"]
            for row, ref in zip(rows, reference_rows, strict=True):
                for key in ("id", "repeat", "input_ids"):
                    assert row[key] == ref[key], (arm, panel, key)
                assert row["token_ids"] == ref["token_ids"][0]
            result["solo"][panel][arms[arm]] = dict(exact=len(rows), request_tok_s=
                sum(len(r["token_ids"]) for r in rows) / sum(r["elapsed_s"] for r in rows))
    result["forced_yields"] = {}
    for arm, check in raw["fidelity"].items():
        result["forced_yields"][arm] = dict(cases={
            k: {field: v[field] for field in ("input_tokens", "prefill_yields", "identical_tensors")}
            for k, v in check["cases"].items()}, released_cancelled_hidden=check["released_cancelled_hidden"],
            solo_prefill_median_ms={k: median(v) for k, v in check["solo_prefill_ms"].items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(report(parser.parse_args().archive), indent=2))
