"""Swap four live sequences twice and compare every output with a fixed-pool run."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import subprocess


def generate(plan, worker, swap, partition=False, cancel=False):
    plan = deepcopy(plan)
    domain, = plan["compute"]
    plan["options"]["entry"] = plan["release"]["muxrt_model.json"]["source"]
    if swap:
        plan.pop("fixed_memory")
        plan["resident_mib"]["cpu:0"] += 64
        plan["options"]["kv_swap_mib"] = 64
        if partition:
            plan["options"]["kv_swap_scope"] = "session"
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            if "ok" not in response:
                raise RuntimeError(response)
            return response["ok"]

        def batch(ids):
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
            def submit(key):
                data = dict(input_ids=[1, 2, 3, 4] * 32 + [11 + int(key)], max_new_tokens=32, stream=partition)
                ask("open", request=dict(id=key, task="generate", input=data))
            for key in ids:
                submit(key)
            if partition:
                return isolate(ask, submit, batch, domain, swap, cancel)
            for index in range(32):
                if swap and index in (6, 20):
                    receipt = ask("trim_memory", domain=domain, mib=64)
                    if receipt["released_mib"] != 64:
                        raise ValueError("incomplete release")
                    for grant in (5, 27, 32):
                        if any(row["phase"] != "cache_wait" for row in batch(ids)):
                            raise ValueError("advanced a session without full KV backing")
                        ask("grow_cache", domain=domain, mib=grant)
                rows = batch(ids)
            return [row["output"]["token_ids"] for row in rows]
        finally:
            if proc.poll() is None:
                ask("unload")


def isolate(ask, submit, batch, domain, swap, cancel):
    # Match launch widths in the fixed control by omitting just the blocked row.
    counts = dict.fromkeys("01234", 0)
    done = {}

    def step(keys, blocked=None):
        for key, row in zip(keys, batch(keys), strict=True):
            if key == blocked:
                if row["phase"] != "cache_wait" or row.get("tokens", 0) or "delta" in row:
                    raise ValueError("unbacked row advanced")
                continue
            if row["tokens"] != 1:
                raise ValueError("mapped row stalled")
            if "output" in row:
                done[key] = row["output"]["token_ids"]
                if counts[key] != 31 or len(done[key]) != 32:
                    raise ValueError("truncated output")
            elif row["delta"]["index"] != counts[key]:
                raise ValueError("discontinuous stream")
            counts[key] += 1

    for _ in range(6):
        step(list("2013"))  # slot 2 is the oldest active slot
    if swap and ask("trim_memory", domain=domain, mib=64)["released_mib"] != 64:
        raise ValueError("incomplete release")
    ids = list("0123")
    if cancel:
        ask("cancel", id="2")
        ids[2] = "4"
        submit("4")
    for grant in (0, 5, 27):
        if swap and grant:
            ask("grow_cache", domain=domain, mib=grant)
        for _ in range(3):
            step(ids if swap else list("013"), ids[2])
    if swap:
        ask("grow_cache", domain=domain, mib=32)
    if cancel:
        step(["4"])
    while len(done) < 4:
        step([key for key in ids if key not in done])
    return done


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
        for cancel in (False, True):
            reference = generate(plan, args.worker, False, True, cancel)
            restored = generate(plan, args.worker, True, True, cancel)
            if reference != restored:
                raise ValueError("session isolation changed output")
            print(plan["model"], "matched isolated streams, cancellation", cancel)
