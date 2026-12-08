"""Check binary64 values at both model boundaries independently of JSON formatting."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from aiohttp.test_utils import TestClient, TestServer

from tests.scheduler.device_headroom import catalog
from tests.plugins.http_model_package import application, request
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT

MODEL = """
import struct
import torch

def load_model(context):
    weights = (context["root"] / "weights").read_bytes()
    values = [x for (x,) in struct.iter_unpack(">d", weights)]
    stored = torch.tensor(values, device="cuda", dtype=torch.float64)
    def predict(task, data):
        inputs = torch.tensor(data, device=stored.device, dtype=stored.dtype)
        return {"received": [struct.pack(">d", x).hex() for x in inputs.tolist()],
                "stored": stored.tolist()}
    return predict
"""


async def replay(python, folder, *, numeric_encoder=False):
    # Include powers, adjacent values, signed zero and normal/subnormal exponent boundaries.
    bits = [0, 1 << 63, 1, (1 << 52) - 1, 1 << 52, 0x3fefffffffffffff,
            0x3ff0000000000000, 0x3ff0000000000001, 0x7fefffffffffffff]
    rng = random.Random(420)
    while len(bits) < 1024:
        b = rng.getrandbits(64)
        if (b >> 52) & 0x7ff != 0x7ff:
            bits.append(b)
    raw = b"".join(b.to_bytes(8, "big") for b in bits)
    numbers = [x for (x,) in struct.iter_unpack(">d", raw)]
    expected = [f"{b:016x}" for b in bits]
    package = folder / "probe"
    package.mkdir()
    (package / "weights").write_bytes(raw)
    spec = dict(abi=1, tasks=["transfer"], files=["weights"],
                targets={"cuda": {"resident_mib": {"$device": 384, "cpu:0": 768},
                                  "work_mib": {"$device": 1}, "session_mib": {}}})
    if numeric_encoder:
        spec["targets"]["cuda"]["result_encoder"] = "plugins.common.transport.numeric_json:encode"
    (package / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    config = catalog(package, "--python", python)
    plan, = config["plans"]
    job = dict(id="transfer", task="transfer", input=numbers)
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"))
    with serve(folder, config, env) as sock:
        async with TestClient(TestServer(application(sock, enabled=["native"]))) as client:
            http = (await request(client, "infer", job))["ok"]
    sdk = json.loads(subprocess.check_output([ROOT / "target/release/examples/stream_input",
                     folder / "catalog.json", plan["id"]], input=json.dumps(job) + "\n",
                     text=True, env=env, timeout=120))["ok"]
    result = {}
    for entry, row in (("http", http), ("sdk", sdk)):
        output_bits = [struct.pack(">d", x).hex() for x in row["stored"]]
        result[entry] = {name: sum(a != b for a, b in zip(expected, actual, strict=True))
                         for name, actual in (("input_bit_mismatches", row["received"]),
                                              ("output_bit_mismatches", output_bits))}
    return dict(device=plan["compute"][0], finite_binary64_values=len(bits), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--numeric-encoder", action="store_true",
                        help="run the managed worker with the optional native JSON result encoder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = asyncio.run(replay(args.python.resolve(), Path(tmp), numeric_encoder=args.numeric_encoder))
    if args.numeric_encoder:
        result["frame_encoder"] = "plugins.common.transport.numeric_json:encode"
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    assert all(n == 0 for key in ("http", "sdk") for n in result[key].values()), result
