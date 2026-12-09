"""Check the optional worker encoder against ABI 1 JSON and row-local failures."""
from datetime import datetime
import json
from pathlib import Path
import random
import struct
import sys
import unittest

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.forward import ModelOutputError
from runtime.worker_frames import encode_frame, encode_reply, error_text

try:
    from plugins.common.transport.numeric_json import encode
except ModuleNotFoundError as exc:
    if exc.name != "pydantic_core":
        raise
    encode = None


@unittest.skipIf(encode is None, "numeric result encoder requires pydantic-core")
class NumericFrames(unittest.TestCase):
    def test_error_text_names_bare_key_and_empty_errors(self):
        self.assertEqual(error_text(KeyError("input_ids")), "KeyError: 'input_ids'")
        self.assertEqual(error_text(RuntimeError()), "RuntimeError")
        self.assertEqual(error_text(ValueError("bad width")), "bad width")

    def test_finite_float_bits_and_standard_fallback(self):
        rng = random.Random(8192)
        bits = [0, 1 << 63, 1, (1 << 52) - 1, 1 << 52, 0x7fefffffffffffff]
        while len(bits) < 4096:
            n = rng.getrandbits(64)
            if ((n >> 52) & 2047) != 2047:
                bits.append(n)
        values = [struct.unpack(">d", n.to_bytes(8, "big"))[0] for n in bits]
        decoded = json.loads(encode({"values": values}))["values"]
        self.assertEqual([struct.pack(">d", n) for n in decoded],
                         [n.to_bytes(8, "big") for n in bits])
        for value in ({"NaN": ["Infinity", "你好🎵"]}, {None: 7, 2: "b"},
                      (True, None, 1 << 100, -21), [1.0, "ok", 2]):
            self.assertEqual(json.loads(encode(value)), json.loads(encode_frame(value)))

    def test_invalid_values_keep_the_standard_failure(self):
        cycle = []
        cycle.append(cycle)
        for value in (cycle, [float("nan")], [-float("inf")], float("inf"), b"text",
                      datetime(2025, 1, 1), "\ud800", {"\ud800": 1}):
            with self.assertRaises(ModelOutputError) as standard:
                encode_frame(value)
            with self.assertRaises(ModelOutputError) as numeric:
                encode(value)
            self.assertEqual(str(numeric.exception), str(standard.exception))

    def test_bad_batch_member_preserves_the_other_output(self):
        released = []
        reply = {"ok": [{"id": "a", "ok": {"output": [1.0, -0.0]}},
                        {"id": "b", "ok": {"output": [float("nan")]}}]}
        result = json.loads(encode_reply("tick_batch", {}, reply, released.append, encoder=encode))
        good, bad = result["ok"]
        self.assertEqual(struct.pack(">d", good["ok"]["output"][1]), struct.pack(">d", -0.0))
        self.assertEqual(bad["error_kind"], "model_output_error")
        self.assertEqual(released, ["b"])
