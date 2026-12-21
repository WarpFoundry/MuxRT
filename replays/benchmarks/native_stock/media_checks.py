"""Shared checks for live and archived installed-service outputs (stdlib only)."""
import math
import re

from whisper_reference import TEXT
from whisper_bench import wer


def check_files(results):
    replies = results["framed"]
    joint = results["joint"].lower()
    if ("red" not in results["png"].lower() or "blue" not in joint
            or not any(w in joint for w in ("speaking", "speech"))
            or "fellow americans" not in results["wav"].lower()
            or wer(TEXT, results["asr"]) > .10 or len(replies) != 4
            or replies[0] != replies[-1] or any(row["truncated"] for row in replies)
            or replies[2]["text"].strip() or "fellow americans" not in replies[1]["text"].lower()
            or wer(TEXT, replies[0]["text"]) > .10 or replies[0] in replies[1:3]):
        raise ValueError("file or framed audio regression")


def check_allocations(models, allocations):
    if set(models) != set(allocations):
        raise ValueError("incomplete activation receipts")
    for row in allocations.values():
        receipt = row["receipt"]
        counters = ("used_bytes", "high_water_bytes", "pool_limit_bytes", "backed_bytes", "driver_mib", "peak_mib")
        if (any(type(receipt[k]) is not int for k in counters)
                or type(row["reserved_mib"]) is not int or type(row["unbacked_mib"]) is not int
                or type(receipt.get("sealed", False)) is not bool
                or (receipt.get("sealed") and receipt["pool_limit_bytes"] != receipt["backed_bytes"])
                or not 0 < receipt["used_bytes"] <= receipt["high_water_bytes"]
                <= receipt["pool_limit_bytes"] <= receipt["backed_bytes"] <= receipt["driver_mib"] << 20
                or not 0 < receipt["driver_mib"] <= receipt["peak_mib"] == row["reserved_mib"]
                or row["unbacked_mib"] != row["reserved_mib"] - receipt["driver_mib"]):
            raise ValueError("invalid fixed pool usage or accounting margin")


def check_panels(panels, isolated_rgb):
    if len({"allocations" in panel for panel in panels}) > 1:
        raise ValueError("partial activation evidence")
    for panel, third in zip(panels, ("sd", "omni"), strict=True):
        if "allocations" in panel:
            check_allocations(panel["models"], panel["allocations"])
        rows = panel["outputs"]
        if (set(rows) != {"asr", "llm", third} or wer(TEXT, rows["asr"]["text"]) > .10
                or rows["llm"]["text"].strip().strip(".").lower() != "paris"):
            raise ValueError("missing or incorrect shared responses")
        if third == "sd":
            if rows["sd"]["rgb_sha256"] != isolated_rgb or rows["sd"]["phases"].count("denoise") != 20:
                raise ValueError("shared image or denoising steps changed")
        else:
            answer = rows["omni"]["text"].lower()
            if "red" not in answer or not any(w in answer for w in ("speech", "speaking")):
                raise ValueError("wrong shared multimodal answer")


def check_images(images, cases):
    if len(cases) != 3:
        raise ValueError("expected three image controls")
    for row, case in zip(images, cases, strict=True):
        if (row["prompt"] != case["prompt"] or not re.fullmatch("[0-9a-f]{64}", row["rgb_sha256"])
                or row["phases"] != ["condition"] + ["denoise"]*20 + ["decode_image"]
                or not math.isfinite(row["psnr_db"]) or row["psnr_db"] < 20
                or not .85 <= row["ssim"] <= 1):
            raise ValueError("invalid isolated image evidence")
