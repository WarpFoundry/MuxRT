"""Time identical warm requests against one embedding release in the public service."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.integration.four_gpu_tasks import EVIDENCE
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


def measure(package, worker, binary, repeats, *, extended_shapes=False):
    texts = json.loads((EVIDENCE / "reference.json").read_text())["embedding"]["text"]
    cases = (texts, ["今天的天气很好。"], list(reversed(texts)), ["长文本" * 30])
    if extended_shapes:
        cases += (["中" * 126] * 4, ["中" * 510] * 8, ["中" * 510] * 4,
                  ["中" * 254] * 8, ["中" * 253] * 8)
    samples = [[] for _ in cases]
    hashes = {}
    config = dict(
        models=[dict(path=str(package.resolve()), prewarm=False, outside_pool_mib=192)]
    )
    with TemporaryDirectory() as folder:
        env = dict(
            os.environ,
            MUXRT_CATALOG_TOOL=str(ROOT / "tools/catalog.py"),
            MUXRT_CACHE=folder + "/cache",
            MUXRT_MODEL_PYTHON=str(worker.resolve()),
            OMP_NUM_THREADS="4",
        )
        with measured_service(Path(folder), config, env, binary=binary.resolve()) as (sock, controller_digest):
            (plan,) = call(sock, {"models": True})["plans"]
            for iteration in range(-4, repeats):
                for i, batch in enumerate(cases):
                    job = dict(
                        id=f"embedding-{iteration}-{i}",
                        controller_sha256=controller_digest, plan=plan,
                        task="embedding",
                        input=dict(texts=batch, return_usage=True),
                    )
                    start = perf_counter_ns()
                    reply = call(sock, job)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    values = reply["ok"]
                    digest = sha256(
                        json.dumps(values, sort_keys=True).encode()
                    ).hexdigest()
                    assert digest == hashes.setdefault(i, digest)
                    if iteration >= 0:
                        samples[i].append(elapsed)
            instance = call(sock, {"instances": True})["instances"][plan]
    return dict(
        controller_sha256=controller_digest, plan=plan,
        bindings=instance["load_report"]["stage_bindings"],
        output_sha256=hashes,
        request_ms=samples,
        grant=instance["load_report"]["fixed_memory"]["reserved_mib"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--extended-shapes", action="store_true")
    args = parser.parse_args()
    data = measure(args.package, args.worker, args.binary, args.repeats, extended_shapes=args.extended_shapes)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
