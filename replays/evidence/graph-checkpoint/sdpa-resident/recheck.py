"""Reconcile measured SDPA previews, independent imports and cancellation trials."""
from pathlib import Path
import json
import hashlib

from axonmill.compilers import restore_decoder, select_regions
from axonmill.compilers.resident_graphs import compare, read


def verify(root):
    binding = {}
    for key, name in zip("ab", ("smol", "qwen")):
        receipt, pair, audit = [read(root/name/(file+".json")) for file in ("sources", "pair", "weight-audit")]
        files = pair["files"]
        first, second, recorded, trials = (restore_decoder.read(root/name, f)
                                            for f in ("run-0", "run-1", "policy", "trials"))
        policy = select_regions.replay_policy(first, [second], receipt["tuning"]["max_session_mib"],
                                              selector=select_regions.decode_first,
                                              min_speedup=1., require_top_scores=True)
        plan = json.loads(trials)["plans"][policy["selected"]]
        encoded = (json.dumps(plan, indent=2, allow_nan=False)+"\n").encode()
        if (json.loads(recorded) != policy or policy["selected"] != receipt["tuning"]["selected"]
                or policy["artifact"]["graph_sha256"] != receipt["physical_plan_sha256"]
                or hashlib.sha256(encoded).hexdigest() != files["prefix-plan.json"]):
            raise ValueError(f"selection differs for {name}")
        if (receipt["capture_attention"] != "sdpa" or set(pair["mappings"]) != {"pt2", "onnx"}
                or set(pair["sources"]) != {"pt2", "onnx"}
                or any(receipt[k] != pair[k] for k in ("sources", "planner_sha256", "host_sha256", "planned_from"))
                or receipt["files"] != {**files, "mapping.json": pair["mappings"]["onnx"]}
                or audit["weights_sha256"] != files["package/weights.bin"]
                or receipt["physical_plan_sha256"] != receipt["tuning"]["graph_sha256"]
                or not audit["verified_parameters"]):
            raise ValueError(f"preview or audit mismatch for {name}")
        binding[key] = (pair["host_sha256"], files, receipt["physical_plan_sha256"])
    result = {}
    for origin in ("onnx", "pt2"):
        comparison = compare(*(read(root/f"{origin}-{mode}.json.gz") for mode in ("plain", "reduced")))
        context = comparison["binding"]
        for key, (host, files, plan) in binding.items():
            model = context["models"][key]
            if (context["host_sha256"] != host or model["graph_sha256"] != plan
                    or model["manifest_sha256"] != files["package/muxrt_model.json"]
                    or model["worker_sha256"] != files["package/worker"]
                    or model["weights_sha256"] != files["package/weights.bin"]):
                raise ValueError(f"unrelated deployment for {key}")
        if result and context != result["onnx"]["binding"]:
            raise ValueError("imports differ")
        result[origin] = comparison
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).parent), indent=2))
