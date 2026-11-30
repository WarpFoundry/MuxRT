"""Check the projection capture budget through the real Qwen execution plan."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from tests.integration.service import ROOT, chat


def independent_buckets():
    import torch

    sys.path.insert(0, str(ROOT / "src/plugins/devices"))
    from cuda_graph import ProjectionGraphs
    from torch.nn.functional import linear

    weights = (
        torch.arange(8192 * 32, device="cuda", dtype=torch.float32).reshape(-1, 32) % 17
    )
    graphs = ProjectionGraphs([1, 4])
    saved = []
    for width in [1, 3, 1, 1, 1]:
        x = weights.new_full((width, 32), len(saved) + 1)
        saved.append((graphs.project(x, weights), linear(x, weights)))
    before = graphs.bucket_report()
    assert len(graphs.pinned_weight_storages()) == 1 and len(before) == 2
    assert all(e["private_pool_bytes"] > 0 for e in before)
    assert graphs.owned_bytes == sum(e["owned_bytes"] for e in before)
    least = min(
        before,
        key=lambda e: (e["replays"] * e["capture_ms"] / e["owned_bytes"], e["rows"]),
    )
    one = graphs.trim(1048576)
    assert one["evicted_graph_buckets"] == [least["rows"]] and one["released_mib"] > 0
    (remaining,) = graphs.bucket_report()
    for width in [1, 3]:
        x = weights.new_full((width, 32), -width)
        saved.append((graphs.project(x, weights), linear(x, weights)))
    (after,) = graphs.bucket_report()
    assert (
        after["rows"] == remaining["rows"]
        and after["replays"] == remaining["replays"] + 1
    )
    assert graphs.pinned_weight_storages()
    two = graphs.trim(graphs.owned_bytes)
    assert (
        two["evicted_graph_buckets"] == [after["rows"]]
        and not graphs.pinned_weight_storages()
    )
    for output, expected in saved:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    views = ProjectionGraphs([1])
    for weight in (weights, weights[:128], weights[:256:2]):
        x = weight.new_ones((1, weight.shape[1]))
        torch.testing.assert_close(
            views.project(x, weight), linear(x, weight), rtol=0, atol=0
        )
    assert len(views.entries) == 3 and len(views.pinned_weight_storages()) == 1
    limited = ProjectionGraphs([1])
    x = weights.new_full((1, 32), 3)
    with patch.object(
        limited, "_capture", side_effect=torch.OutOfMemoryError()
    ) as capture:
        for _ in range(2):
            torch.testing.assert_close(limited.project(x, weights), linear(x, weights))
        capture.assert_called_once()
    assert limited.disabled == {1}
    return dict(
        before=before,
        first_trim=one,
        last_trim=two,
        verified_outputs=len(saved),
        shared_storage_views_verified=len(views.entries),
        injected_oom_used_eager=True,
    )


def run(catalog):
    config = json.loads(catalog.read_text())
    plan = next(p for p in config["plans"] if p["model"] == "Qwen3.5-0.8B")
    config["plans"] = [plan]
    (device,) = plan["compute"]
    plan["resident_mib"][device] = 2712
    plan["options"].update(keep_mib=2200, cuda_graph_buckets=[1])
    job = chat("graph", "Count from one:", 8)
    job["trace"] = True
    data = json.dumps(job) + "\n"
    evidence = {"independent_buckets": independent_buckets()}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "catalog.json"
        for budget in (0, 1, 3, 600):
            plan["options"]["cuda_graph_bucket_mib"] = {"1": budget}
            path.write_text(json.dumps(config))
            if budget == 600:
                result = subprocess.run(
                    [ROOT / "target/release/examples/stream_input", path, plan["id"]],
                    input=data,
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                assert (
                    result.returncode
                    and "CUDA graph buckets exceed resident memory" in result.stderr
                ), result
                evidence[str(budget)] = {"load_refused": True}
                continue
            result = subprocess.run(
                [ROOT / "target/release/muxrt", "run", path],
                input=data,
                text=True,
                capture_output=True,
                check=True,
                timeout=120,
            )
            reply = json.loads(result.stdout)
            output = reply["ok"]["token_ids"]
            if budget == 0:
                expected = output
            assert output == expected
            row = reply["trace"][-1]["resources"]
            replays, owned = row["cuda_graph_replays"], row["cuda_graph_owned_bytes"]
            captured = row["cuda_graph_capture_ms"] > 0
            disabled = row["cuda_graph_disabled_buckets"]
            if budget == 0:
                assert not captured and replays == owned == 0
            elif budget == 1:
                assert captured and disabled == [1] and replays == owned == 0
            else:
                assert replays > 0 and 0 < owned <= budget * 1048576 and disabled == []
            if budget == 3:
                # The graph and the KV pool share the device, but retain separate grant ownership.
                sdk_catalog = Path(folder) / "paged.json"
                pools = json.loads(path.read_text())
                paged = pools["plans"][0]
                paged["options"].update(kv_page_tokens=8, kv_pool_mib=16)
                paged["resident_mib"][device] += 16
                sdk_catalog.write_text(json.dumps(pools))
                sample = subprocess.run(
                    [
                        ROOT / "target/release/examples/renew_resident",
                        sdk_catalog,
                        plan["id"],
                        device,
                    ],
                    input=data,
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=120,
                )
                record = json.loads(sample.stdout)
                assert record["ordinary"]["cuda_graph_owned_bytes"] == 0
                assert record["resumed"]["cuda_graph_owned_bytes"] == owned
                trimmed_quota = record["trim"]["resident_pool_bytes"][device]["quota"]
                final_quota = record["resumed"]["resident_pool_bytes"][device]["quota"]
                assert trimmed_quota == 17 << 20 and final_quota == 19 << 20
                evidence["sdk_renewal"] = dict(
                    object=record["object"],
                    mib=record["granted_mib"],
                    output_equal=record["output_equal"],
                    invalid_grants_rejected=record["overgrant_and_duplicate_rejected"],
                    kv_budget_mib=16,
                    trimmed_quota_bytes=trimmed_quota,
                    restored_quota_bytes=final_quota,
                    eager_bytes=0,
                    resumed_bytes=owned,
                )
            evidence[str(budget)] = dict(
                replays=replays,
                owned_bytes=owned,
                captured=captured,
                disabled=disabled,
                token_ids=output,
            )
    return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("catalog", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args.catalog), indent=2) + "\n")
