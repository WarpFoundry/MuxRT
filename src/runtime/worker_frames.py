"""Serialize ABI 1 replies and isolate invalid package output to its request."""

from importlib import import_module
import json

from runtime.forward import ModelOutputError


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


def bind_frame_encoder(selected):
    if selected is None:
        return encode_frame
    module, symbol = selected.split(":")
    encoder = getattr(import_module(module), symbol)
    if not callable(encoder):
        raise TypeError(f"worker result encoder {selected} must be callable")
    return encoder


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
                row["ok"].setdefault("telemetry", {}).update(report)
    return encode_frame(reply)
