"""Recompute the four reported medians from raw process rows without a GPU."""
import argparse
import json
from pathlib import Path
from statistics import median

from whisper_bench import wer
from whisper_reference import TEXT
from qwen_bench import FACTS, QUESTIONS, normalize

ROOT = Path(__file__).resolve().parents[2] / "evidence"
PAIRS = {
    "vllm": "native-comparison/qwen-math",
    "transformers": "native-comparison/omni-rc3",
    "diffusers": "sd15/pairs",
    "faster-whisper": "native-comparison/whisper-rc3",
}


def load(path):
    return json.loads((ROOT / path).read_text())


def check_output(baseline, row):
    if baseline == "vllm":
        answers = row["quality"]
        assert len(row["ids"]) == 128 and len(answers) == 5
        for item, (question, expected) in zip(answers, QUESTIONS):
            assert item["question"] == question
            assert not item["assistant_prefix"]
            assert item["thinking"] == question.endswith("Reply with the number only.")
            assert normalize(item["answer"]) == expected
    elif baseline == "transformers":
        assert row["result"]["input_tokens"] == 150 and len(row["result"]["ids"]) == 32
        q = row["quality"]
        assert "red" in q["red"].lower() and "blue" in q["blue"].lower()
        assert "red" in q["joint"].lower()
        assert any(word in q["joint"].lower() for word in ("speech", "speaking"))
        speech = q["audio"].removeprefix("The transcription of the recording is: ")
        assert wer("And so my fellow Americans ask", speech) <= .10
    elif baseline == "diffusers":
        cases = load("sd15/quality.json")
        assert len(cases) == 3 and all(c["psnr_db"] >= 20 and c["ssim"] >= .85 for c in cases)
        if row["engine"] != "native":
            cases = load("sd15/fixtures.json")["cases"]
        assert row["rgb_sha256"] == cases[0]["rgb_sha256"]
    else:
        assert wer(TEXT, row["text"]) == row["wer"] <= .10


def check_series(baseline, folder):
    rows = {"native": [], baseline: []}
    environment = load(folder + "/environment.json")
    assert environment["gpu"].startswith("NVIDIA GeForce RTX 5060 Ti,")
    assert environment["poll_interval_s"] == .02
    if baseline == "vllm":
        assert environment["tokens"] == 256
    for i in range(1, 6):
        for engine in rows:
            row = load(f"{folder}/{i}-{engine}.json")
            assert row["pair"] == i and row["engine"] == engine
            assert row["position"] == (1 if (engine == "native") == (i % 2 == 1) else 2)
            assert len(row["resident_s"]) == 3 and median(row["resident_s"]) == row["median_s"]
            assert row["units_s"] == row.get("units", 1) / row["median_s"]
            check_output(baseline, row)
            rows[engine].append(row)
        if baseline == "faster-whisper":
            assert rows["native"][-1]["wer"] <= rows[baseline][-1]["wer"] + .02
    summary = {e: {k: median(r[k] for r in runs)
                   for k in ("median_s", "cold_s", "peak_mib", "units_s")}
               for e, runs in rows.items()}
    gain = 1 - summary["native"]["median_s"] / summary[baseline]["median_s"]
    assert dict(summary, improvement=gain) == load(folder+"/summary.json")
    print(baseline, f"{gain:.2%}", summary)
    return gain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true",
                        help="audit the archived Transformers and Diffusers comparisons")
    if not parser.parse_args().historical:
        raise SystemExit("Qualification pending SGLang-Omni and SGLang Diffusion pairs. "
                         "Use --historical to audit the archived report.")
    print("Historical comparison only. Current release qualification remains pending.")
    if not __debug__:
        raise RuntimeError("run without Python optimization flags")
    for series, items in [("qwen-pairs", QUESTIONS), ("qwen-facts", FACTS)]:
        for engine in ("native", "vllm"):
            counts = []
            for i in range(1, 6):
                answers = load(f"native-comparison/{series}/{i}-{engine}.json")["quality"]
                assert [a["question"] for a in answers] == [q for q, _ in items]
                counts.append(sum(normalize(a["answer"]) == expected
                                  for a, (_, expected) in zip(answers, items)))
            print(series, engine, "unassisted scores out of five", counts)
    winners = {b for b, folder in PAIRS.items() if check_series(b, folder) >= .10}
    assert len(winners) >= 2 and winners.intersection({"transformers", "diffusers"})
