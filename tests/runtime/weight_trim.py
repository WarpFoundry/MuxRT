"""Reclaim GPU weights from a live generation session to run a second model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call, chat


def run(catalog, graphs=False, prefix=False, pages=False, graph_only=False, baseline_runner=None, hold_graph=False):
    config = json.loads(catalog.read_text())
    plans = {p["model"]: p for p in config["plans"]}
    source = plans["Qwen3.5-0.8B"]
    target = plans["kev-0.8b"]
    if baseline_runner:
        config["plugins"][source["plugin"]]["args"] = [str(baseline_runner.resolve())]
    device, = source["compute"]
    assert target["compute"] == [device] and device.startswith("cuda:")
    if graphs or graph_only:
        source["options"].update(keep_mib=2200, cuda_graph_buckets=[1])
        source["resident_mib"][device] = 2712
    # Force physical reclamation even after the scheduler borrows all unused prefix/page quota.
    deficit = 212 if prefix else 96
    if graph_only:
        deficit = 1
        source["options"]["cuda_graph_bucket_mib"] = {"1": 3}
        if hold_graph:
            # After Kev's workspace and session release, 2 MiB remain above Qwen's step.
            source["work_mib"][device] = target["work_mib"][device] + target["session_mib"][device] - 1
    if prefix:
        source["options"].update(kv_page_tokens=8, kv_pool_mib=32, prefix_cache_mib=200, prefix_share_scope="test")
        source["resident_mib"][device] += 232
    if pages:
        deficit = 3
        source["context"] = 768
        source["options"].update(kv_page_tokens=8, kv_pool_mib=8)
        source["resident_mib"][device] += 8
    cap = sum(target[k][device] for k in ("resident_mib", "session_mib", "work_mib"))
    cap += source["resident_mib"][device] + source["session_mib"][device] - deficit
    config["devices"][device] = cap
    prompt = "Copy these words exactly: " + "red blue green gold " * 16
    if pages:
        prompt = "Copy these words exactly: " + "red blue green gold " * 140
    background = chat("background", prompt, 48)
    decision = dict(id="decision", model=target["model"], task="classify", priority=8, trace=True,
                    input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                               options=["David", "Marie"]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.json"
        path.write_text(json.dumps(config))
        sock = Path(tmp) / "muxrt.sock"
        server = subprocess.Popen([ROOT / "target/release/muxrt", "serve", path, sock])
        try:
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            if prefix:
                seed = call(sock, dict(id="seed", model=source["model"], task="next-token",
                                       input=dict(input_ids=list(range(40, 180)), k=4, prefix_share_scope="test")))
                assert "ok" in seed, seed
            reference = call(sock, dict(background, id="alone"))
            assert "ok" in reference, reference
            with ThreadPoolExecutor(1) as clients:
                future = clients.submit(call, sock, background)
                time.sleep(0.10)
                front = call(sock, decision)
                resumed = future.result()
        finally:
            server.terminate()
            server.wait(timeout=20)
    assert resumed["ok"] == reference["ok"]
    assert front["ok"]["option_index"] == 1
    life = front["instance_lifecycle"][source["id"]]
    trim = life["last_memory_trim" if prefix or pages or (graphs or graph_only) and not baseline_runner else "last_weight_trim"]
    assert "last_unload" not in life and trim["confirmed_mib"] > 0, life
    assert trim["report"]["allocator_returned_bytes"] >= trim["confirmed_mib"] * 1048576
    assert resumed["trace"][0]["turn"] < front["trace"][0]["turn"] < resumed["trace"][-1]["turn"]
    before = reference["trace"][-1]["resources"]["retained_weight_bytes"]["cuda"]
    after = resumed["trace"][-1]["resources"]["retained_weight_bytes"]["cuda"]
    renewal = None
    grant = None
    waits = []
    if pages:
        grant = resumed["instance_lifecycle"][source["id"]]["last_cache_grant"]
        waits = [t for t in resumed["trace"] if t["phase"] == "cache_wait"]
        assert all(t["tokens"] == 0 for t in waits) and waits, resumed
        assert trim["report"]["page_released_mib"] >= deficit, trim
        assert trim["report"]["removed_weight_bytes"] == 0 and before == after, trim
        assert grant["granted_mib"] > 0 and grant["remaining_debt_mib"] < trim["report"]["page_released_mib"]
        final_budget = resumed["trace"][-1]["resources"]["kv_pages"]["budget_bytes"]
        assert final_budget == (8 - grant["remaining_debt_mib"]) * 1048576
    elif prefix:
        report = trim["report"]
        assert report["confirmed_prefix_bytes"] > 0 and report["evicted_prefix_entries"] > 0, trim
        assert report["confirmed_prefix_bytes"] <= 200 * 1048576 - report["prefix_budget_bytes"]
        assert report["confirmed_prefix_bytes"] + before - after >= trim["confirmed_mib"] * 1048576
    elif graph_only and not baseline_runner:
        report = trim["report"]
        initial, final = [r["trace"][-1]["resources"] for r in (reference, resumed)]
        assert report["evicted_graph_buckets"] == [1] and initial["cuda_graph_owned_bytes"] >= 1048576
        assert report["removed_weight_bytes"] == 0 and after == before
        loan = report["released_objects_mib"]["projection/1"]
        rows = [t for t in resumed["trace"] if t["turn"] > front["trace"][0]["turn"]]
        eager = [t for t in rows if t["resources"]["cuda_graph_owned_bytes"] == 0]
        assert len(eager) >= 2 and any(t["resources"].get("optional_resident_object") for t in eager)
        assert all(t["resources"]["graph_pinned_weight_bytes"] == 0 for t in eager)
        grant = resumed["instance_lifecycle"][source["id"]].get("last_resident_grant")
        if hold_graph:
            assert grant is None and len(eager) == len(rows)
            assert final["cuda_graph_capture_ms"] == initial["cuda_graph_capture_ms"]
        else:
            assert grant["object"] == "projection/1" and grant["granted_mib"] == loan
            assert final["cuda_graph_owned_bytes"] == initial["cuda_graph_owned_bytes"]
            assert final["cuda_graph_capture_ms"] > initial["cuda_graph_capture_ms"]
            assert final["graph_pinned_weight_bytes"] == initial["graph_pinned_weight_bytes"] > 0
            assert all(t["resources"]["cuda_graph_owned_bytes"] > 0 for t in rows[len(eager):])
        renewal = dict(loan_mib=loan, grant=grant, eager_turns=[t["turn"] for t in eager],
                       post_decision_steps=len(rows), outstanding=final["cuda_graph_disabled_buckets"])
    else:
        assert before - after >= trim["confirmed_mib"] * 1048576, (before, after, trim)
    if graphs or baseline_runner:
        initial = reference["trace"][-1]["resources"]
        final = resumed["trace"][-1]["resources"]
        assert final["graph_pinned_weight_bytes"] == initial["graph_pinned_weight_bytes"] > 0
        assert final["cuda_graph_replays"] > initial["cuda_graph_replays"]
        assert final["cuda_graph_capture_ms"] == initial["cuda_graph_capture_ms"]
    return dict(device=device, budget_mib=cap, deficit_mib=deficit, background_tokens=resumed["ok"]["token_ids"],
                matches_independent=True, decision=front["ok"], trim=trim,
                **(dict(grant=grant, waits=waits) if pages else {}),
                **(dict(renewal=renewal) if renewal else {}),
                first_turn=resumed["trace"][0]["turn"], decision_turn=front["trace"][0]["turn"],
                last_turn=resumed["trace"][-1]["turn"],
                before=reference["trace"][-1]["resources"], after=resumed["trace"][-1]["resources"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--graphs", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prefix", action="store_true")
    mode.add_argument("--pages", action="store_true")
    mode.add_argument("--graph-only", action="store_true")
    p.add_argument("--baseline-runner", type=Path, help="old Qwen worker for the graph-only comparison")
    p.add_argument("--hold-graph", action="store_true", help="leave less than the recapture headroom")
    args = p.parse_args()
    if args.hold_graph and (not args.graph_only or args.baseline_runner):
        p.error("--hold-graph requires the current worker and --graph-only")
    if args.baseline_runner and not args.graph_only or args.graph_only and args.graphs:
        p.error("--baseline-runner requires --graph-only; --graph-only already enables graphs")
    args.output.write_text(json.dumps(run(args.catalog, args.graphs, args.prefix, args.pages, args.graph_only, args.baseline_runner, args.hold_graph), indent=2)+"\n")
