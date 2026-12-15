"""Exercise full paged KV, both CUDA graph widths and the largest prefill."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import argparse
from math import ceil


def measure(plan, root, cap=None):
    worker = root/"worker"
    domain, = plan["compute"]
    peak = plan["resident_mib"][domain] + plan["work_mib"][domain]
    plan["options"]["entry"] = str(root/"muxrt_model.json")
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "ok" not in reply:
                raise RuntimeError(reply)
            return reply["ok"]

        def receipt():
            return ask("fixed_ready", peak_mib={domain: peak})

        ask("prepare_fixed_pool", domain=domain, peak_mib=peak,
            outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
        ask("load", plan=plan)
        activation = receipt()
        context = plan["context"]
        width = plan["max_sessions"]
        if width != 2 or context != 1024 or plan["chunk"] != 256:
            raise ValueError("expected two 1024-token sessions with 256-token chunks")
        runs = []
        for size, generate in [(2, 1), (2, 4), (1, 4), (2, 4)]:
            ids = [str(i) for i in range(size)]
            for i in ids:
                tokens = [100 + (j + int(i)*11) % 997 for j in range(context-generate+1)]
                payload = dict(input_ids=tokens, max_new_tokens=generate)
                if cap is not None:
                    payload["prefill_chunk"] = cap
                ask("open", request=dict(id=i, task="generate", input=payload))
            phases = []
            prefill = []
            for offset in range(0, len(tokens), 256):
                window = min(256, len(tokens)-offset)
                parts = ceil(window/(cap or 256))
                base, extra = divmod(window, parts)
                prefill.extend([base+1]*extra + [base]*(parts-extra))
            cached = 0
            for turn, count in enumerate(prefill + [1]*(generate-1)):
                rows = ask("tick_batch", ids=ids) if size > 1 else [dict(ok=ask("tick", id=ids[0]))]
                expected = "prefill" if turn < len(prefill) else "decode"
                if len(rows) != size or any(row["ok"]["phase"] != expected for row in rows):
                    raise ValueError("unexpected prefill or decode")
                cached += count
                if any(r["ok"]["telemetry"]["cached_tokens"] != cached for r in rows):
                    raise ValueError("incomplete KV coverage")
                phases.append(expected)
            outputs = [r["ok"]["output"]["token_ids"] for r in rows]
            if any(len(o) != generate for o in outputs):
                raise ValueError("short output")
            runs.append(dict(width=size, phases=phases, outputs=outputs, receipt=receipt()))
        if runs[1]["outputs"] != runs[-1]["outputs"]:
            raise ValueError("page reuse changed output")
        ask("unload")
    if proc.returncode:
        raise RuntimeError("worker failed")
    return dict(worker_sha256=sha256(worker.read_bytes()).hexdigest(), activation=activation, runs=runs)


def main(binary, directory, cap=None):
    catalog = json.loads(subprocess.check_output([binary, "resolve", directory/"deploy.json"]))
    report = {}
    for plan in catalog["plans"]:
        if "generate" in plan.get("step_batch", {}):
            name = plan["model"]
            report[name] = measure(plan, directory/name/"package", cap)
    if not report:
        raise ValueError("no dense models")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefill-chunk", type=int)
    args = parser.parse_args()
    main(args.binary.resolve(), args.directory.resolve(), args.prefill_chunk)
