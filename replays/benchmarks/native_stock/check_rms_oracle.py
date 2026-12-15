"""Audit live residual replays, packed rounding errors and post-attention trials."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_staggered import ROOT, audit, read, schedule, score
from rms_oracle import prompts
import sequence_panel
import warehouse

FOLDER = ROOT.parent/"staggered"/"rms-oracle"
PROBE = "e9abc01cb31958cdeacbe7451667904c11cb01b6d54d736e1d0c48a2817969a3"
BASE = "7a219ccb6977d1fb239f899ed090acf352dbf84299002b1f43db02373b7d7357"
TRIAL = "46d1e1718009b21a25a6107b257d406992905cc89076a55b34a82b22705d648b"


def errors(model, folder=FOLDER, probe=PROBE):
    data = read(folder, "oracle")
    if data["worker"] != probe:
        raise ValueError("unexpected probe")
    expected = {}
    for group, name in (("lookup", "stock-native"), ("length", "native-single")):
        ref = read(ROOT.parent/"long-grid", "nvfp4-"+name)
        if (any(data[k] != ref[k] for k in ("gpu", "files"))
                or data["layout"] != ref["resident_layout"]
                or data["files"]["tokenizer.json"] != sha256((model/"tokenizer.json").read_bytes()).hexdigest()):
            raise ValueError("checkpoint, layout or device changed")
        expected[group] = {r["id"]: r["tokens"][0] for r in ref["trials"][0]}
    summary = {}
    for row, (group, item) in zip(data["trials"], prompts(model), strict=True):
        if (row["group"] != group or row["id"] != item["id"]
                or row["prompt"] != sha256(json.dumps(item["tokens"]).encode()).hexdigest()
                or row["token"] != expected[group][item["id"]]):
            raise ValueError("input or first token changed")
        size = len(item["tokens"])
        for i, (record, site) in enumerate(zip(row["records"], ["input", "post"]*36, strict=True)):
            n = 1 if i == 71 and size >= 128 else size
            if record["site"] != site or record["rows"] != n:
                raise ValueError("unexpected reduction shape")
            totals = summary.setdefault(group+"-"+site, dict(rows=0, baseline=[0]*3, refined=[0]*3))
            totals["rows"] += n
            for arm in ("baseline", "refined"):
                for j, (value, limit) in enumerate(zip(record[arm], (2560, 2560, 160), strict=True)):
                    if type(value) is not int or not 0 <= value <= n*limit:
                        raise ValueError("invalid rounding count")
                    totals[arm][j] += value
    return summary


def check(model):
    result = {"errors": errors(model)}
    timing = schedule(model, False)
    _, reference = audit("nvfp4", "vllm-0", timing)
    for name, worker in (("base1", BASE), ("trial1", TRIAL), ("trial2", TRIAL), ("base2", BASE)):
        stats, outputs = audit("nvfp4", "timing-final", timing, candidate=FOLDER/name, worker=worker)
        if outputs != reference:
            raise ValueError(f"timing output drift in {name}")
        result[name] = stats

    result.update(quality(model, FOLDER/"quality", TRIAL))
    return result


def quality(model, source, worker):
    result = {}
    panel = schedule(model, True)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    tasks = (sequence_panel.prepare(model, warehouse.PROFILE)["rows"], warehouse.prepare(model)["rows"]*2)
    _, pairs = audit("nvfp4", "quality-final", panel, candidate=source, worker=worker)
    candidate, _ = score(tokenizer, *tasks, pairs)
    result["trial_scores"] = list(map(sum, candidate))
    for arm, folder in (("original", None), ("fresh", FOLDER.parent/"nvfp4-reductions")):
        for name in ("quality-vllm-0", "quality-vllm", "quality-vllm-320"):
            _, pairs = audit("nvfp4", name, panel, controls=folder)
            correct, _ = score(tokenizer, *tasks, pairs)
            result[arm+"-"+name] = dict(scores=list(map(sum, correct)), lost=[
                [item["id"] for i, item in enumerate(items) if correct[j][i] and not candidate[j][i]]
                for j, items in enumerate(tasks)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    report = check(args.model)
    print(json.dumps(report, indent=2))
    if args.require_parity and any(any(v["lost"]) for k, v in report.items() if "vllm" in k):
        raise SystemExit("candidate did not retain every correct answer")
