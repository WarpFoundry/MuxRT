"""A CUDA ABI worker that implements single-call inference and memory measurements."""

import json
import os
import sys

from plugins.devices.cuda.device_plugin import prepare_fixed_pool, profile_memory


def serve():
    mode = os.environ["PROFILE_TEST_MODE"]
    pool = None
    with open(os.environ["PROFILE_TEST_COMMANDS"], "a", buffering=1) as log:
        for line in sys.stdin:
            frame = json.loads(line)
            op = frame["op"]
            job = frame.get("request", {})
            print(json.dumps([os.getpid(), op, job.get("id")]), file=log)
            reply = {}
            if op == "hello":
                reply["ok"] = dict(abi=1, stateless_infer=mode == "hello")
            elif op == "load":
                import torch
                weight = torch.tensor(2, device="cuda")
                reply = dict(ok={}, stateless_infer=mode == "load")
            elif op == "infer":
                values = torch.tensor(job["input"], device=weight.device)
                reply["ok"] = dict(phase="scale", output=(values * weight).tolist())
            elif op == "profile_memory":
                reply["ok"] = profile_memory(frame["domain"], frame["reset"])
            elif op == "prepare_fixed_pool":
                pool = prepare_fixed_pool(frame["domain"], frame["peak_mib"], frame["outside_pool_mib"])
                reply["ok"] = dict(prepared=True)
            elif op == "fixed_ready":
                reply["ok"] = pool.receipt()
            elif op == "unload":
                reply["ok"] = {}
            else:
                reply["error"] = f"unsupported operation {op}"
            print(json.dumps(reply), flush=True)
            if op == "unload":
                break


if __name__ == "__main__":
    serve()
