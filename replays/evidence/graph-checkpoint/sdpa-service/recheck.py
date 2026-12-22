"""Check saved service transcripts and graph identities without a CUDA installation."""
import gzip
import hashlib
import json
from pathlib import Path

from axonmill.compilers.check_resident import validate_cases, validate_slots
from axonmill.compilers.resident_graphs import compare, read


def verify(root):
    source = root.parent/"sdpa-resident"
    mapping = read(root/"mapping.json")["members"]
    raw = gzip.decompress((root/"manifest.json.gz").read_bytes())
    manifest = json.loads(raw)
    tasks = manifest["tasks"]
    members = manifest["targets"]["cuda"]["worker_options"]["resident_graphs"]
    if len(tasks) != 2 or set(tasks) != set(mapping):
        raise ValueError("group tasks changed")
    identities = []
    for origin in ("onnx", "pt2"):
        service = read(root/f"service-{origin}.json")
        audit = read(root/f"audit-{origin}.json")
        names = ("smol", "qwen")
        expected = [read(source/n/"pair.json")["mappings"][origin] for n in names]
        if service["source_mappings"] != expected:
            raise ValueError("unrelated source formats")
        binding = compare(*(read(source/f"{origin}-{mode}.json.gz")
                            for mode in ("plain", "reduced")))["binding"]
        for key, task, member in zip("ab", tasks, members, strict=True):
            model = binding["models"][key]
            if (task != member["task"] or "decode_graph" in member["graph"]["prefix"]
                    or any(model[k] != mapping[task][k] for k in
                           ("worker_sha256", "manifest_sha256", "weights_sha256", "graph_sha256",
                            "direct_stream", "session_mib"))):
                raise ValueError("invalid group binding")
        if (audit["tasks"] != tasks or audit["manifest_sha256"] != hashlib.sha256(raw).hexdigest()
                or any(service[k] != audit[k] for k in ("host_sha256", "worker_sha256", "manifest_sha256"))
                or validate_cases(binding, tasks, service["cases"]) != audit["matched_tokens"]
                or validate_slots(service["slots"], service["cases"]) != audit["slot_reuses"]):
            raise ValueError("service validation failed")
        identities.append((audit, [row["actual"] for row in service["cases"]]))
    if identities[0] != identities[1]:
        raise ValueError("frontend results differ")
    return identities[0][0]


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).parent), indent=2))
