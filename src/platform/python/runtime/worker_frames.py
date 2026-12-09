"""Serialize ABI 1 replies and isolate invalid package output to its request."""

import os
import json

from runtime.forward import ModelOutputError
from runtime.worker_memory import attach_memory_feedback


_dump = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode


def encode_frame(value):
    try:
        wire = _dump(value)
        if not wire.isascii():
            wire.encode("utf-8")
        return wire
    except (TypeError, ValueError, RecursionError) as exc:
        detail = str(exc).encode("utf-8", "backslashreplace").decode()
        raise ModelOutputError(f"worker result cannot be encoded as JSON: {detail}") from exc


def error_text(exc):
    """Readable error text. str(KeyError('x')) is just "'x'", so name the type when the message alone says nothing."""
    text = str(exc)
    if isinstance(exc, KeyError) or not text:
        return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return text


def bind_frame_encoder(selected):
    if selected is None:
        return encode_frame
    from runtime.release_modules import installed_callable
    return installed_callable(selected, "worker result encoder", os.environ.get("MUXRT_RELEASE_ROOT"))


def encode_reply(op, request, reply, release, pool_report=None, *, encoder=encode_frame):
    if op not in ("infer", "batch", "tick", "tick_batch"):
        encoder = encode_frame
    try:
        return encoder(reply)
    except ModelOutputError as exc:
        reason = str(exc)

    if op == "tick":
        release(request["id"])
    if op not in ("batch", "tick_batch") or "ok" not in reply:
        return encode_frame({"error": reason, "error_kind": "model_output_error"})

    # Valid batches take one encoding pass. Inspect individual rows only on failure.
    for index, row in enumerate(reply["ok"]):
        try:
            encode_frame(row)
        except ModelOutputError as exc:
            ident = row["id"]
            if op == "tick_batch":
                release(ident)
            reply["ok"][index] = {"id": ident, "error_kind": "model_output_error",
                                  "error": str(exc)}

    if pool_report is not None:
        report = pool_report()
        reply["batch_report"] = report
        for row in reply["ok"]:
            if "ok" in row:
                attach_memory_feedback(row["ok"], report)
    return encode_frame(reply)
