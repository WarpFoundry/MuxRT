"""Exercise hybrid prefix reuse and divergence against fresh paged and continuous execution."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call, chat


def run(catalog):
    config = json.loads(catalog.read_text())
    paged, = config["plans"]
    device, = paged["compute"]
    assert device.startswith("cuda:") and paged["options"]["kv_page_tokens"] == 8
    paged["chunk"] = 12
    dense = deepcopy(paged)
    dense["id"] += "-continuous-control"
    options = dense["options"]
    del options["kv_page_tokens"]
    initially_ungranted = dense.pop("cache_growth_mib", {}).get(device, 0)
    dense["resident_mib"][device] -= options.pop("kv_pool_mib") - initially_ungranted
    dense["resident_mib"][device] -= options.pop("prefix_cache_mib", 0)
    options.pop("prefix_share_scope", None)
    config["plans"].append(dense)
    paged["resident_mib"][device] += 104 - paged["options"].get("prefix_cache_mib", 0)
    paged["options"].update(prefix_cache_mib=104, prefix_share_scope="local-regression")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.json"
        path.write_text(json.dumps(config))
        sock = Path(tmp) / "muxrt.sock"
        proc = subprocess.Popen([ROOT / "target/release/muxrt", "serve", path, sock])
        try:
            for _ in range(500):
                if sock.exists() or proc.poll() is not None:
                    break
                time.sleep(0.01)
            def submit(name, plan, ids, scope=None):
                payload = dict(input_ids=ids, select_ids=[17, 18, 19, 20, 21, 22, 23, 24])
                if scope:
                    payload["prefix_share_scope"] = scope
                result = call(sock, dict(id=name, model=plan["model"], plan=plan["id"],
                                         task="next-token", input=payload, trace=True))
                assert "ok" in result, result
                return result
            ids = [42 + (i * 13) % 709 for i in range(63)]
            submit("seed", paged, ids, "local-regression")
            branch = ids[:53] + [480, 481, 482, 483, 484, 485]
            shared = submit("branch", paged, branch, "local-regression")
            private = submit("private", paged, branch, "another-scope")
            reference = submit("continuous", dense, branch)
            assert shared["ok"] == private["ok"], (shared["ok"], private["ok"])
            assert all("prefix_hit_tokens" not in tick["resources"] for tick in private["trace"])
            shared_steps = [t for t in shared["trace"] if t["phase"] == "prefill"]
            private_steps = [t for t in private["trace"] if t["phase"] == "prefill"]
            hit = shared_steps[0]["resources"]["prefix_hit_tokens"]
            assert hit == 48 and sum(t["tokens"] for t in shared["trace"]) == len(branch)-hit
            err = max(abs(x-y) for x, y in zip(shared["ok"]["logp"], reference["ok"]["logp"]))
            # BF16 reductions may round differently; both paths must agree on these logits within 0.125 nat.
            assert err <= 0.125, err
            decode = chat("paged-chat", "What is six times seven? Answer with the two digits only.", 4)
            a = call(sock, dict(decode, model=paged["model"], plan=paged["id"]))
            b = call(sock, dict(decode, model=dense["model"], id="dense-chat", plan=dense["id"]))
            assert a["ok"] == b["ok"], (a, b)
            return dict(device=device, plan=paged["id"], hit_tokens=hit, branch_tokens=len(branch),
                        paged_prefill_steps=len(shared_steps), private_prefill_steps=len(private_steps),
                        max_logp_error=err, selected_ids=shared["ok"]["ids"], paged_logp=shared["ok"]["logp"],
                        continuous_logp=reference["ok"]["logp"], shared_equals_private=True,
                        greedy=a["ok"], final_resources=shared["trace"][-1]["resources"])
        finally:
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="single Qwen generation CUDA plan with 8-token KV pages")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.catalog), indent=2)+"\n")
