"""Recompute the two resident comparisons that have matched external baselines."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from paired import summarize
from qwen_bench import QUESTIONS, normalize
from whisper_bench import wer
from whisper_reference import JFK, TEXT, WEIGHTS


def read(path):
    return json.loads(path.read_bytes())


def quality(engine, records):
    if engine == "vllm":
        scores = []
        for row in records:
            questions = row["quality"]
            if (row["units"] != 128 or len(row["ids"]) != 128
                    or any(type(t) is not int or t < 0 for t in row["ids"])
                    or [(q["question"], q["expected"]) for q in questions] != list(QUESTIONS)):
                raise ValueError("unexpected text workload")
            scores.append(sum(normalize(q["answer"]) == q["expected"] for q in questions))
        return dict(correct=scores, passed=all(n == len(QUESTIONS) for n in scores))
    if any(row["units"] != 11 for row in records):
        raise ValueError("unexpected speech duration")
    errors = [wer(TEXT, row["text"]) for row in records]
    rates = {e: [err for row, err in zip(records, errors, strict=True) if row["engine"] == e]
             for e in ("native", engine)}
    return dict(wer=rates, passed=all(a <= .10 and a <= b+.02
                                     for a, b in zip(rates["native"], rates[engine], strict=True)))


def audit(root):
    raw = (root/"graph.json").read_bytes()
    graph = json.loads(raw)
    media = read(root/"media.json")
    version = graph["version"]
    archive = graph["archives"][f"muxrt-{version}-linux-x86_64.tar.gz"]
    if (media["graph_report_sha256"] != sha256(raw).hexdigest() or media["version"] != version
            or media["archive_sha256"] != archive or media["wav_sha256"] != JFK
            or media["host_sha256"] != graph["decoder"]["host_sha256"]):
        raise ValueError("mixed release evidence")
    gpu = graph["decoder"]["imports"]["onnx"]["mixed"]["hardware"].rsplit(", ", 1)[0]
    result = {}
    for task, engine in (("asr", "faster-whisper"), ("text", "vllm")):
        folder = root/task
        env = read(folder/"environment.json")
        if (env["gpu"] != gpu or env["binary_sha256"] != media["host_sha256"]
                or env["poll_interval_s"] != .02):
            raise ValueError("different device, host or sampling policy")
        if task == "asr":
            ref = read(Path(__file__).resolve().parents[2]/"evidence/whisper-tiny/reference.json")
            if (env["precision"], env["wav"], env["checkpoint"], env["fp16"]) != ("FP16", JFK, WEIGHTS, ref["fp16"]):
                raise ValueError("unmatched audio or speech checkpoint")
        elif (env["quality_panel"] != "original" or env["precision"] != "BF16" or env["tokens"] != 256
              or sha256(env["prompt"].encode()).hexdigest() != env["prompt_sha256"]):
            raise ValueError("unmatched text panel")
        if task == "text" and "sdk_entry" in env:
            if env["sdk_entry"] != "stream" or env.get("sdk_sha256") != media["host_sha256"]:
                raise ValueError("stream client does not match the installed host")
        records = []
        for i in range(1, 6):
            order = ("native", engine) if i % 2 else (engine, "native")
            for name in order:
                row = read(folder/f"{i}-{name}.json")
                if row["engine"] != name:
                    raise ValueError("mislabeled paired result")
                records.append(row)
        stats = summarize(engine, records)
        stats["quality"] = quality(engine, records)
        stats["passed"] = stats["quality"]["passed"] and all(stats["parity"].values())
        result[task] = stats
    return dict(version=version, resident=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-pass", action="store_true", help="fail if either resident comparison fails")
    args = parser.parse_args()
    report = audit(args.root)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_pass and not all(r["passed"] for r in report["resident"].values()):
        raise SystemExit(1)
