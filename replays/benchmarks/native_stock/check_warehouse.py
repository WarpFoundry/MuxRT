"""Audit answer quality separately from raw token parity on the packaged CLI template."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from check_long_grid import ROOT, read
from check_long_prefill import ANCHORS, tokens
from phase_bench import file_digest_ids
from warehouse import PROFILE, Tokenizer, prepare

WORKER = "397f6c3d3918d2427fe932f5ce651c289f1de57b8a399f9f4491c5d792f6aa7e"


def check(mode, model):
    panel = prepare(model)
    prompts = [(r["id"], r["tokens"], None) for r in panel["rows"]]
    digest = sha256((json.dumps(panel)+"\n").encode()).hexdigest()
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(t) for t in json.loads(PROFILE.read_text())["stops"]}
    ref = read(ANCHORS.parent/"long-prefill", mode+"-vllm-single")
    deployment = read(ROOT, mode+"-native-group")
    outputs, answers = {}, {}
    for engine in ("vllm", "native"):
        data = read(ROOT, f"{mode}-stock-{engine}")
        if (data["engine"] != engine or data["input_sha256"] != file_digest_ids(prompts)
                or data["panel"] != digest or data["files"]["tokenizer.json"] != panel["tokenizer"]
                or any(data[k] != ref[k] for k in ("gpu", "concurrency", "files", "output_length"))):
            raise ValueError("changed input panel or checkpoint")
        if engine == "native":
            if (data["version"] != "MuxRT 0.2.0-rc42" or data["worker"] != WORKER
                    or any(data[k] != deployment[k] for k in (
                        "plugin_sha256", "resident_layout", "device_resident_mib"))):
                raise ValueError("unexpected rc42 worker or configuration")
        elif data["version"] != ref["version"] or data["runtime"] != ref["runtime"]:
            raise ValueError("reference settings changed")
        trial, = data["trials"]
        outputs[engine], answers[engine] = [], {}
        for row, item in zip(trial, panel["rows"], strict=True):
            if row["id"] != item["id"] or row["inputs"] != len(item["tokens"]):
                raise ValueError("unexpected warehouse query")
            ids = tokens(row)
            outputs[engine].append(ids)
            end = next((i for i, value in enumerate(ids) if value in stops), len(ids))
            answers[engine][item["id"]] = tokenizer.decode(ids[:end]).strip()
    expected = {item["id"]: item["answer"] for item in panel["rows"]}
    scores = {engine: sum(answer == expected[key] for key, answer in data.items())
              for engine, data in answers.items()}
    return dict(correct=scores, total=len(expected), expected=expected, answers=answers,
                changed_answers=[key for key in expected if answers["native"][key] != answers["vllm"][key]],
                changed_sequences=sum(a != b for a,b in zip(outputs["native"], outputs["vllm"], strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    results = {mode: check(mode, model) for mode, model in vars(args).items()}
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if any(r["changed_answers"] or r["changed_sequences"] for r in results.values()):
        raise SystemExit("warehouse output mismatch")
