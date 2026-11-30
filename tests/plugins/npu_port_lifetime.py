"""Interleave NPU sessions on the same producer and check ownership at resume."""

import argparse
import hashlib
import json
import os
import tempfile
from array import array
from pathlib import Path

from tests.scheduler.npu_session_workspace import build
from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def replay(root, blob, python):
    config, plan, _ = build(
        root, blob, python, chain=True, model_file="port_session.py"
    )
    (queue,) = plan["compute"]
    busy = Path("/sys/bus/pci/devices") / queue.split(":", 1)[1] / "npu_busy_time_us"
    with serve(root, config, os.environ | {"MUXRT_CACHE": str(root / "cache")}) as sock:
        for ident, seed in (("saved", 3), ("stale", 7), ("current", 11)):
            reply = call(
                sock,
                {
                    "id": ident,
                    "plan": plan["id"],
                    "task": "permute",
                    "input": {"seed": seed, "save": ident == "saved"},
                },
            )
            assert reply.get("partial") == "produced", reply

        def resume(ident):
            return call(
                sock,
                {
                    "append_input": ident,
                    "chunk": {"sequence": 0, "end": True, "data": None},
                },
            )

        def loaded():
            return call(sock, {"instances": True})["instances"][plan["id"]][
                "lifecycle"
            ]["last_load_ms"]

        initial = loaded()
        before = int(busy.read_text())
        rejected = resume("stale")
        assert "borrowed NPU output expired" in rejected.get("error", ""), rejected
        delta = int(busy.read_text()) - before
        assert delta == 0
        outputs = {}
        for ident, seed in (("saved", 3), ("current", 11)):
            actual = resume(ident)
            expected = hashlib.sha256(array("i", [seed]) * (256 * 1024)).hexdigest()
            assert actual.get("ok") == expected, actual
            outputs[ident] = expected
        assert loaded() == initial and outputs["saved"] != outputs["current"]
        return {
            "device": queue,
            "expired_error": rejected["error"],
            "rejected_npu_busy_us": delta,
            "outputs": outputs,
            "same_instance": True,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("blob", "python", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as path:
        result = replay(Path(path), args.blob, args.python)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
