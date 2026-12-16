"""Compare fixed and measured prefill views within one CUDA worker grant."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def run(worker, root, plan, offer, gpu, length):
    options = dict(plan["worker_options"], entry=str(root / "muxrt_model.json"),
                   muxrt_resident_layout=offer["id"])
    del options["muxrt_resident_layouts"]
    resident = plan["resident_mib"]["$device"] + offer["extra_mib"]
    peak = resident + plan["work_mib"]["$device"]
    bound = dict(plan, options=options, resident_mib={"$device": resident})
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "ok" not in reply:
                raise ValueError(reply)
            return reply["ok"]

        try:
            ask("prepare_fixed_pool", domain="cuda:" + gpu, peak_mib=peak, outside_pool_mib=192)
            start = time.perf_counter_ns()
            report = ask("load", plan=bound)
            load = time.perf_counter_ns() - start
            views = report.get("bf16_prefill_views", [])
            if "measured" in offer["id"]:
                grant = report["bf16_prefill_grant_bytes"]
                assert report["bf16_prefill_probe_tokens"] == length and views
                assert all(0 <= v["copies"] <= v["available"] and
                           (not v["copies"] or v["saving_us"] > 0) for v in views)
                assert sum(v["copies"] * v["bytes"] for v in views) <= grant
            samples, tokens = [], []
            for i in range(16):
                key = str(i)
                data = dict(input_ids=list(range(i + 1, i + 1 + length)), max_new_tokens=1)
                start = time.perf_counter_ns()
                ask("open", request=dict(id=key, task="generate", input=data))
                result = ask("tick", id=key)
                elapsed = time.perf_counter_ns() - start
                assert len(result["output"]["token_ids"]) == 1
                tokens.extend(result["output"]["token_ids"])
                if i >= 4:
                    samples.append(elapsed)
            return dict(layout=offer["id"], peak_mib=peak, load_ns=load, views=views,
                        samples_ns=samples, tokens=tokens)
        finally:
            proc.stdin.close()


def compare(plugin, model, output, depth, lengths):
    worker = plugin / "worker"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                  text=True).splitlines()[0]
    results = dict(worker=hashlib.sha256(worker.read_bytes()).hexdigest(), model=model.name, runs={})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in model.iterdir():
            if path.name not in ("plugin.json", "muxrt_model.json"):
                (root / path.name).symlink_to(path.resolve())
        descriptor = root / "plugin.json"
        cfg = json.loads((plugin / "plugin.json").read_text())
        cfg.update(bf16_single_copy=True, bf16_prefill_cache=True, max_sessions=4)
        for n in lengths:
            runs = []
            for measured in (False, True, True, False):
                current = dict(cfg)
                current.pop("bf16_prefill_probe_tokens", None)
                if measured:
                    current.update(bf16_prefill_probe_tokens=n)
                descriptor.write_text(json.dumps(current))
                plan = json.loads(subprocess.check_output([worker, "--inspect", root, descriptor]))["target"]
                offers = plan["worker_options"]["muxrt_resident_layouts"]
                if not 1 <= depth <= len(offers):
                    raise ValueError("requested grant depth unavailable")
                result = run(worker, root, plan, offers[depth-1], gpu, n)
                if runs:
                    assert result["tokens"] == runs[0]["tokens"]
                    assert result["peak_mib"] == runs[0]["peak_mib"]
                runs.append(result)
                print(n, result["layout"], [v["copies"] for v in result["views"]],
                      round(result["load_ns"]/1e6, 2),
                      round(statistics.median(result["samples_ns"])/1e6, 3), flush=True)
            results["runs"][n] = runs
    output.write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plugin", "model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--depth", required=True, type=int)
    parser.add_argument("--lengths", type=int, nargs="+", default=[96, 263, 384])
    compare(**vars(parser.parse_args()))
