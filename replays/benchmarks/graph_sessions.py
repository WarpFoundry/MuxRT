"""Exercise decoder admission, cancellation and reuse at a fixed admission limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier

from builders.graph.batch import sha
from .graph_group import call, serving


def owners(sock):
    rows = call(sock, {"resources": True})["owners"]
    return sorted(row["request"] for row in rows if row["kind"] == "session")


def exercise(host, folder):
    manifest = folder/"package/muxrt_model.json"
    target = json.loads(manifest.read_bytes())["targets"]["cuda"]
    capacity = target["max_sessions"]
    width = target.get("step_batch", {}).get("forward", 1)
    if not 1 <= width <= min(8, capacity) or not 2 <= capacity <= 64:
        raise ValueError("expected at least two sessions and a valid batch width")
    count = 18
    lengths = (15, 16, 17, 31, 32, 33)
    prompts = {str(i): list(range(3+i, 3+i+lengths[i % len(lengths)])) for i in range(capacity+1)}

    def request(key, split):
        data = dict(token_ids=prompts[key], max_new_tokens=count)
        if split:
            data.update(max_new_tokens=1, more_generation=True)
        return dict(model="graph", task="forward", trace=split, id=key, input=data)

    deploy = folder/"deploy.json"
    if json.loads(deploy.read_bytes()) != dict(models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("expected local graph deployment")
    with serving(host, deploy) as (sock, _):
        reference = {k: call(sock, request(k, False))["ok"]["token_ids"] for k in prompts}
    if (any(len(ids) != count for ids in reference.values())
            or len(set(map(tuple, reference.values()))) < 2):
        raise ValueError("incomplete or indistinguishable controls")

    with serving(host, deploy) as (sock, _):
        def open_session(k):
            result = call(sock, request(k, True), timeout=30)
            expected = dict(position=len(prompts[k]), token_ids=reference[k][:1])
            if (result.get("id") != k or result.get("await_input") is not True
                    or result["next_sequence"] != 0 or result["partial"] != expected):
                raise ValueError("different first token or input boundary")

        active = list(prompts)[:-1]
        for key in active:
            open_session(key)
        before = owners(sock)
        if before != sorted(active):
            raise ValueError("missing resident session")
        removed = active.pop(1)
        if call(sock, {"cancel": removed}).get("cancel_requested") is not True:
            raise ValueError("cancellation rejected")
        replacement = str(capacity)
        open_session(replacement)
        active.append(replacement)
        after = owners(sock)
        if after != sorted(active):
            raise ValueError("unexpected owner after slot reuse")
        barrier = Barrier(capacity, timeout=30)

        def resume(k):
            barrier.wait()
            result = call(sock, dict(append_input=k, chunk=dict(sequence=0, end=True,
                                                               data=dict(max_new_tokens=count-1))))
            if result["id"] != k or result["ok"]["token_ids"] != reference[k]:
                raise ValueError("concurrent continuation differs from isolated control")
            widths = [step["batch_width"] for step in result["trace"] if step["phase"] == "decode"]
            if len(widths) != count-1 or not all(1 <= w <= width for w in widths):
                raise ValueError("invalid decode schedule")
            return widths

        with ThreadPoolExecutor(capacity) as pool:
            order = active[::-1]
            traces = dict(zip(order, pool.map(resume, order), strict=True))
        if max(map(max, traces.values())) != width:
            raise ValueError("configured step width was never exercised")
        remaining = owners(sock)
        if remaining:
            raise ValueError("session still owned after completion")
    return dict(manifest_sha256=sha(manifest), mapping_sha256=sha(folder/"mapping.json"),
                worker_sha256=sha(manifest.parent/"worker"), weights_sha256=sha(manifest.parent/"weights.bin"),
                max_sessions=capacity, batch_size=width, session_mib=target["session_mib"]["$device"],
                before=before, cancelled=removed, after=after, remaining=remaining,
                decode_widths=traces, isolated_ids=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = {name: exercise(args.host, getattr(args, name)) for name in ("onnx", "pt2")}
    if results["onnx"]["mapping_sha256"] == results["pt2"]["mapping_sha256"]:
        raise ValueError("expected distinct source mappings")
    for field in ("batch_size", "max_sessions", "isolated_ids", "worker_sha256", "weights_sha256"):
        if results["onnx"][field] != results["pt2"][field]:
            raise ValueError("different frontend results")
    print(json.dumps(dict(host_sha256=sha(args.host), imports=results), indent=2))


if __name__ == "__main__":
    main()
