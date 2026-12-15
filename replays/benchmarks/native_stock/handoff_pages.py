"""Force two CUDA prefill pauses, cancel a sibling and overwrite shared scratch."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from dual import fixture, MODELS


def run(directory):
    catalog = json.loads((directory/"catalog.json").read_text())
    plan, = [p for p in catalog["plans"] if p["model"] == MODELS["chat"]]
    root = directory / plan["model"] / "package"
    plan["options"]["entry"] = str(root/"muxrt_model.json")
    domain, = plan["compute"]
    peak = plan["resident_mib"][domain]+plan["work_mib"][domain]
    prompts = fixture("native")
    report = dict(worker=plan["release"]["worker"]["sha256"], pauses=[], outputs={})
    with NamedTemporaryFile() as hint, subprocess.Popen(
            [root/"worker"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=dict(os.environ, MUXRT_WORKER_YIELD_PAGE=hint.name)) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "ok" not in reply:
                raise ValueError(reply)
            return reply["ok"]

        def submit(i):
            ask("open", request=dict(id=str(i), task="generate",
                                     input=dict(input_ids=prompts[i][1], max_new_tokens=64)))

        def finish(i):
            for _ in range(64):
                result = ask("tick", id=str(i))
                if "output" in result:
                    break
            if result["output"]["token_ids"] != prompts[i][2]:
                raise ValueError("output changed after handoff")
            report["outputs"][prompts[i][0]] = result["output"]["token_ids"]

        ask("prepare_fixed_pool", domain=domain, peak_mib=peak,
            outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
        ask("load", plan=plan)
        report["before"] = ask("fixed_ready", peak_mib={domain:peak})
        submit(0)
        submit(1)
        os.pwrite(hint.fileno(), b"\x01", 0)
        for layer in (4, 8):
            pair = ask("tick_batch", ids=["0", "1"])
            if len(pair) != 2:
                raise ValueError("missing session")
            for item in pair:
                row = item["ok"]
                if (row["phase"] != "prefill_layers" or row["telemetry"]["cached_tokens"] != 0
                        or row["telemetry"]["completed_layers"] != layer or row.get("tokens")
                        or "output" in row):
                    raise ValueError(row)
            report["pauses"].append(pair)
        ask("cancel", id="1")
        os.pwrite(hint.fileno(), b"\x00", 0)
        submit(2)
        finish(2)
        finish(0)
        report["after"] = ask("fixed_ready", peak_mib={domain:peak})
        if report["before"]["used_bytes"] != report["after"]["used_bytes"]:
            raise ValueError("pool allocation changed")
        ask("unload")
    if proc.returncode:
        raise RuntimeError("worker failed")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
