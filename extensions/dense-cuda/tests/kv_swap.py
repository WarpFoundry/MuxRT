"""Swap four live sequences twice and compare every output with a fixed-pool run."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import subprocess


def generate(plan, worker, swap):
    plan = deepcopy(plan)
    domain, = plan["compute"]
    plan["options"]["entry"] = plan["release"]["muxrt_model.json"]["source"]
    if swap:
        plan.pop("fixed_memory")
        plan["resident_mib"]["cpu:0"] += 64
        plan["options"]["kv_swap_mib"] = 64
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            if "ok" not in response:
                raise RuntimeError(response)
            return response["ok"]

        def batch():
            rows = ask("tick_batch", ids=ids)
            if [r["id"] for r in rows] != ids:
                raise ValueError("wrong batch order")
            return [r["ok"] for r in rows]

        try:
            if not swap:
                peak = plan["resident_mib"][domain] + plan["work_mib"][domain]
                ask("prepare_fixed_pool", domain=domain, peak_mib=peak,
                    outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
            ask("load", plan=plan)
            if not swap:
                ask("fixed_ready", peak_mib={domain: peak})
            ids = list("0123")
            for key in ids:
                data = dict(input_ids=[1, 2, 3, 4] * 32 + [11 + int(key)], max_new_tokens=32)
                ask("open", request=dict(id=key, task="generate", input=data))
            for index in range(32):
                if swap and index in (6, 20):
                    receipt = ask("trim_memory", domain=domain, mib=64)
                    if receipt["released_mib"] != 64:
                        raise ValueError("incomplete release")
                    for grant in (5, 27, 32):
                        if any(row["phase"] != "cache_wait" for row in batch()):
                            raise ValueError("advanced a session without full KV backing")
                        ask("grow_cache", domain=domain, mib=grant)
                rows = batch()
            return [row["output"]["token_ids"] for row in rows]
        finally:
            if proc.poll() is None:
                ask("unload")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    for plan in json.loads(args.catalog.read_text())["plans"]:
        reference = generate(plan, args.worker, False)
        restored = generate(plan, args.worker, True)
        if reference != restored or any(len(tokens) != 32 for tokens in restored):
            raise ValueError("changed or truncated sequence")
        print(plan["model"], "matched 4 x 32 tokens after two partial-grant cycles")
