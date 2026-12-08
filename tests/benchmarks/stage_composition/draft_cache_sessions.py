"""Verify two interleaved speculative sessions under one fixed GPU grant."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.benchmarks.stage_composition.panel import generated_tokens, generation_input, start_ready
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def replay(deployment, reference, binary, tokens, task="spec-generate"):
    config = json.loads(deployment.read_text())
    config["models"][0]["max_sessions"] = 2
    with gzip.open(reference, "rt") as stream:
        rows = [row for row in map(json.loads, stream) if len(row["token_ids"][0]) == tokens]
    a = rows[0]
    b = next(row for row in rows if row["input_ids"] != a["input_ids"])
    with TemporaryDirectory() as folder:
        root = Path(folder)
        spec = root / "deployment.json"
        spec.write_text(json.dumps(config))
        catalog = json.loads(subprocess.check_output([
            sys.executable, ROOT / "products/muxrt/tools/catalog.py", "--deployment", spec, "--step-slice-ms", "25"
        ]))
        (plan,) = catalog["plans"]
        decoder = plan["options"]["speculative_decoding"]
        buffered_dflash = (decoder["entrypoint"] == "dflash_block:bind"
                           and decoder.get("options", {}).get("draft_cache") == "dense_buffer")
        with serve(root, catalog, dict(os.environ), binary=binary) as sock:
            start_ready(sock, plan["id"])
            stops = [151645, 151643] if task == "spec-generate" else []
            def request(ident, ids, limit, stop_ids=stops):
                data = generation_input(task, [ids], limit, stop_ids)
                return call(sock, dict(id=ident, plan=plan["id"], task=task, trace=True, input=data))
            def output(reply):
                return generated_tokens(task, reply["ok"])
            assert output(request("warm", a["input_ids"][0], 8)) == a["token_ids"][0][:8]
            state = call(sock, {"instances": True})["instances"][plan["id"]]
            warm = state["load_report"]["plugin_warmups"]["speculative_decoding"]
            assert warm["ready"]
            if buffered_dflash:
                assert warm["draft_cache_positions"] > plan["context"] and warm["draft_cache_bytes"] > 0
            def owners():
                return [o for o in call(sock, {"resources": True})["owners"] if o.get("plan") == plan["id"]]
            (resident,) = owners()
            assert resident["kind"] == "resident"
            with ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(request, row["id"], row["input_ids"][0], tokens) for row in (a, b)]
                replies = [f.result() for f in futures]
            assert [output(r) for r in replies] == [row["token_ids"][0] for row in (a, b)]
            traces = [[(t["dispatch_us"], t["finish_us"]) for t in r["trace"]] for r in replies]
            assert max(t[0][0] for t in traces) < min(t[-1][1] for t in traces), traces
            boundary = {}
            if buffered_dflash:
                refused = request("outside", [17], plan["context"])
                assert refused.get("error_kind") == "plan_input_mismatch" and "buffered DFlash context" in refused["error"], refused
                boundary["oversize"] = refused["error"]
            else:
                expected = b["token_ids"][0]
                # Select the first occurrence of a generated token inside the frozen prefix.
                index = next(i for i in range(4, len(expected)) if expected[i] not in expected[:i])
                stopped = output(request("stop", b["input_ids"][0], tokens, [expected[index]]))
                assert stopped == expected[:index + 1], stopped
                boundary["explicit_stop"] = stopped
            assert output(request("after", b["input_ids"][0], 8)) == b["token_ids"][0][:8]
            assert owners() == [resident]
            assert "error" not in call(sock, {"stop_model": plan["id"]})
            wait_for_state(sock, plan["id"], lambda state: state["state"] == "unloaded")
            assert not owners()
            return dict(plan=plan["id"], context=plan["context"], fixed_mib=resident["reserved_mib"],
                        probe=warm, requests=[a["id"], b["id"]], matched_tokens=[tokens, tokens],
                        dispatch_intervals_us=traces, released=True, **boundary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("deployment", "reference", "binary", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--tokens", type=int, default=256)
    cli.add_argument("--task", choices=("spec-generate", "rsi-generate"), default="spec-generate")
    args = cli.parse_args()
    result = replay(args.deployment, args.reference, args.binary.resolve(), args.tokens, args.task)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
