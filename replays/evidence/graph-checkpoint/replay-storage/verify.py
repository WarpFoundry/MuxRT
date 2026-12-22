"""Reconcile storage controls and verify grouped slot replacement on two imports."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

from axonmill.compilers import check_resident, select_regions
from axonmill.compilers.resident_graphs import read
from axonmill.compilers.restore_decoder import read as data

NAMES = ("smol", "qwen")
PLANS = ("seed_graph_reserved", "combined_graph_reserved")


def choices(root):
    result = {}
    for name in NAMES:
        folder = root/name
        receipt = read(folder/"sources.json")
        first, second = (data(folder, "run-"+str(i)) for i in range(2))
        policy = select_regions.replay_policy(first, [second], receipt["tuning"]["max_session_mib"],
                                              selector=select_regions.decode_first, min_speedup=1.,
                                              require_top_scores=True)
        plans = json.loads(data(folder, "trials"))["plans"]
        if (policy != json.loads(data(folder, "policy")) or policy["selected"] != receipt["tuning"]["selected"]
                or policy["artifact"]["graph_sha256"] != receipt["physical_plan_sha256"]
                or policy["host_sha256"] != receipt["host_sha256"] or receipt["capture_attention"] != "sdpa"):
            raise ValueError("unrelated plan selection")
        for key in PLANS:
            sibling = plans[key.removesuffix("_reserved")]
            if (sibling.get("decode_graph") is not True or "reserved_session" in sibling
                    or plans[key] != dict(sibling, reserved_session=True)):
                raise ValueError("storage pair also changed execution")
        if ("parallel_linear" in plans["seed_graph"] or "parallel_linear" not in plans["combined_graph"]
                or plans["seed_graph"]["weights_sha256"] != plans["combined_graph"]["weights_sha256"]):
            raise ValueError("expected independent and combined replay with identical weights")
        summary = {}
        for key in plans:
            scores = [panel[key] for panel in policy["scores"].values()]
            summary[key] = dict(first=min(s["first_speedup"] for s in scores),
                                decode=min(s["decode_speedup"] for s in scores),
                                failures=sorted({f for s in scores for f in s["failures"]}))
        result[name] = dict(selected=policy["selected"], scores=summary)
    return result


def service(root, origin, group=None):
    report = read(root/f"service-{origin}.json")
    binding = read(root/"binding.json")
    for key, name, plan in zip("ab", NAMES, PLANS, strict=True):
        measurement = json.loads(data(root/name, "run-0"))["artifacts"][plan]
        if any(binding["models"][key][k] != v for k, v in measurement.items()):
            raise ValueError("service control differs from measured plan")
        if report["host_sha256"] != read(root/name/"sources.json")["host_sha256"]:
            raise ValueError("service host differs from measurement")
    if group:
        return check_resident.check(binding, group, report, require_slots=True)
    expected = read(root/f"audit-{origin}.json")
    manifest = gzip.decompress((root/"manifest.json.gz").read_bytes())
    mapping = read(root/"mapping.json")["members"]
    if hashlib.sha256(manifest).hexdigest() != expected["manifest_sha256"]:
        raise ValueError("changed grouped manifest")
    members = json.loads(manifest)["targets"]["cuda"]["worker_options"]["resident_graphs"]
    for key, task, member in zip("ab", expected["tasks"], members, strict=True):
        identity = {k: binding["models"][key][k] for k in
                    ("graph_sha256", "weights_sha256", "worker_sha256", "manifest_sha256",
                     "direct_stream", "session_mib")}
        source = check_resident.source_graph(member["graph"], mapping[task], identity)
        if (identity != mapping[task] or task != member["task"]
                or source["prefix"].get("reserved_session") is not True):
            raise ValueError("unverified source reservation")
    if (any(expected[k] != report[k] for k in ("manifest_sha256", "host_sha256", "worker_sha256"))
            or expected["matched_tokens"] != check_resident.validate_cases(binding, expected["tasks"], report["cases"])
            or expected["slot_reuses"] != check_resident.validate_slots(report["slots"], report["cases"])):
        raise ValueError("service results differ")
    return expected


if __name__ == "__main__":
    root = Path(__file__).parent
    if len(sys.argv) == 3:
        print(json.dumps(service(root, sys.argv[1], Path(sys.argv[2])), indent=2))
    else:
        a, b = [service(root, origin) for origin in ("onnx", "pt2")]
        traces = [read(root/f"service-{origin}.json") for origin in ("onnx", "pt2")]
        if (a != b or any(x == y for x, y in zip(*(t["source_mappings"] for t in traces), strict=True))
                or any(x["actual"] != y["actual"] for x, y in zip(*(t["cases"] for t in traces), strict=True))):
            raise ValueError("expected distinct imports and identical results")
        print(json.dumps(dict(choices=choices(root), service=a), indent=2))
