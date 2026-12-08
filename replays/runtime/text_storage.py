"""Compare Qwen/Kev storage reports to the backing allocations reachable on a real device."""

import argparse
from collections import Counter
import gc
import json
import subprocess
from pathlib import Path
import sys
from tests.harness.model_sources import load_qwen_sources
import tempfile

from tests.harness.service import ROOT, chat

load_qwen_sources()
from runner import Instance
import checkpoint


def allocations(tensors):
    blocks = {}
    for tensor in tensors:
        if tensor is not None:
            buf = tensor.untyped_storage()
            if buf.nbytes():
                blocks[(str(buf.device), buf.data_ptr())] = buf.nbytes()
    return blocks


def inspect_state(state, pages):
    tensors = []
    if state is not None:
        for layer in state[1]:
            if hasattr(layer, "pages"):
                for page in layer.pages:
                    pages.update(allocations([page.buffer.data, page.buffer.scales]))
            else:
                tensors.extend(layer)
    return allocations(tensors)


def inspect_worker(w):
    def domain_bytes(blocks):
        counts = dict.fromkeys(w.plan["lazy_session_domains"], 0)
        for (device, _), size in blocks.items():
            domain = "cpu:0" if device == "cpu" else w.accelerator
            counts[domain] += size
        return counts

    pages, indexed, snapshot_pages = {}, {}, {}
    if w.prefixes:
        for node in w.prefixes.lru:
            indexed.update(inspect_state(node.state, snapshot_pages))
        pages.update(snapshot_pages)
        assert w.prefixes.used == sum((indexed | snapshot_pages).values())
    by_session = {}
    owners = Counter()
    live = {}
    for ident, s in w.sessions.items():
        held = inspect_state(s["state"], pages) | allocations(s["hidden"])
        by_session[ident] = held
        owners.update(held.keys())
        live.update(held)
    for buf, _ in w.graph.pages.retired if w.graph.pages else []:
        pages.update(allocations([buf.data, buf.scales]))
    if w.graph.pages:
        assert sum(pages.values()) == w.graph.pages.allocated
        allocated = domain_bytes(pages | indexed)
        for domain, resident in w.pool_report()["resident_pool_bytes"].items():
            assert resident["allocated"] == allocated[domain]
            quota = w.graph.pages.budget if domain == w.accelerator else 0
            assert resident["quota"] == quota + (w.prefixes.budget if w.prefixes else 0)
    shared = {
        k: live[k] for k, count in owners.items() if count > 1 and k not in indexed
    }
    assert w.pool_report()["shared_session_bytes"] == domain_bytes(shared)
    private = {}
    for ident, held in by_session.items():
        exclusive = {
            k: size for k, size in held.items() if k not in indexed and owners[k] == 1
        }
        expected = domain_bytes(exclusive)
        assert (
            w.session_report(w.sessions[ident])["session_allocated_bytes"] == expected
        )
        private[ident] = sum(expected.values())
    return dict(
        private=private,
        shared_only=sum(shared.values()),
        pooled=sum(pages.values()),
        private_by_domain={
            ident: w.session_report(s)["session_allocated_bytes"]
            for ident, s in w.sessions.items()
        },
        indexed=sum(indexed.values()),
        snapshot_page_bytes=sum(snapshot_pages.values()),
        shared_between_sessions=sum(
            live[k] for k, count in owners.items() if count > 1
        ),
    )


def execute(plan, scope=None):
    worker = Instance(plan)
    timeline = {}

    def record(name):
        timeline[name] = inspect_worker(worker)
        return timeline[name]

    classification = plan["tasks"] == ["classify"]
    data = (
        dict(
            state="The parcel was delivered to Marie.",
            question="Who received the parcel?",
            options=["David", "Marie"],
        )
        if classification
        else dict(
            input_ids=[42 + i * 13 % 709 for i in range(53)],
            select_ids=list(range(17, 25)),
        )
    )
    if scope:
        data["prefix_share_scope"] = scope
    task = "classify" if classification else "next-token"
    worker.open(dict(id="first", task=task, input=data))
    record("opened")
    worker.tick("first")
    seed = record("first_step")
    if scope and not classification:
        assert (
            seed["private"]["first"] == 0 and seed["indexed"] > 0 and seed["pooled"] > 0
        )
        worker.open(dict(id="fork", task=task, input=data))
        fork = record("shared_prefix")
        assert fork["shared_between_sessions"] == fork["indexed"] > 0
        assert list(fork["private"].values()) == [0, 0]
        assert worker.sessions["fork"]["prefix_hit_tokens"] == plan["chunk"]
        assert worker.prefixes.evict_one()
        evicted = record("evicted_while_shared")
        assert evicted["indexed"] == 0 and evicted["private"] == fork["private"]
        assert evicted["pooled"] == fork["pooled"]
        worker.release_session("fork")
        after = record("remaining_owner")
        assert after["private"]["first"] == fork["indexed"]
    else:
        assert seed["private"]["first"] > 0
    if not classification:
        while worker.sessions["first"]["at"] < 48:
            assert worker.tick("first")["output"] is None
    # Recover from the snapshot and compare the remaining work with an uninterrupted control.
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint.export(worker, "first", tmp)
        worker.release_session("first")
        placement = checkpoint.restore(worker, "first", tmp)["placement"]
        assert Counter(placement["destination_bytes"]) == (
            Counter(placement["private_destination_bytes"])
            + Counter(placement["pooled_destination_bytes"])
        )
        quota = plan["session_mib"].get(worker.accelerator, 0) << 20
        if worker.elastic_cache and placement["destination_bytes"]["cuda"] > quota:
            assert placement["private_destination_bytes"]["cuda"] <= quota
            # Without a grant in either pool, refuse before any private copy.
            denied = Instance(
                dict(
                    plan,
                    cache_growth_mib={
                        worker.accelerator: plan["options"]["kv_pool_mib"]
                    },
                )
            )
            domain = worker.accelerator
            zero_page_plan = denied.plan
            if denied.prefixes:
                denied.revoke_pool(domain, denied.prefixes.revocable_mib())
            before = denied.graph.transfers.report()
            try:
                checkpoint.restore(denied, "first", tmp)
            except ValueError as exc:
                assert "pool quota 0" in str(exc)
                timeline["empty_pool_refusal"] = str(exc)
            else:
                raise AssertionError("restore used pages without a grant")
            assert not denied.sessions and denied.graph.pages.allocated == 0
            assert denied.graph.transfers.report() == before
            del denied
            if worker.prefixes:
                receiver = Instance(zero_page_plan)
                original = receiver.pool_report()["resident_pool_bytes"][domain]["quota"]
                rebound = checkpoint.restore(receiver, "first", tmp)["placement"]
                assert rebound["pooled_destination_bytes"] == placement["pooled_destination_bytes"]
                assert receiver.graph.pages.budget == receiver.prefixes.lent_mib << 20
                assert receiver.graph.pages.budget > 0
                assert receiver.pool_report()["resident_pool_bytes"][domain]["quota"] == original
                timeline["pool_rebalanced_for_restore_mib"] = receiver.prefixes.lent_mib
                del receiver
        worker.index_session(worker.sessions["first"])
        restored = record("restored")
        assert restored["private"]["first"] > 0
    while True:
        row = worker.tick("first")
        if row.get("output") is not None:
            break
    finished = record("last_step")
    assert (
        row["telemetry"]["session_allocated_bytes"]
        == finished["private_by_domain"]["first"]
    )
    if classification:
        marked = sum(allocations(worker.sessions["first"]["hidden"]).values())
        assert 0 < marked <= finished["private"]["first"]
        timeline["decision_head_bytes"] = marked
    worker.release_session("first")
    assert (
        not worker.session_storage.references and not worker.session_storage.by_session
    )
    record("released")
    control = dict(data)
    control.pop("prefix_share_scope", None)
    worker.open(dict(id="control", task=task, input=control))
    while True:
        expected = worker.tick("control")["output"]
        if expected is not None:
            break
    worker.release_session("control")
    assert expected == row["output"]
    if not classification:
        ids = ["short", "long"]
        for ident, repeats in zip(ids, [3, 7]):
            worker.open(chat(ident, "Copy exactly: " + "red blue green " * repeats, 24))
            while not worker.ready(worker.sessions[ident]):
                assert worker.tick(ident)["output"] is None
        replies = worker.tick_batch(ids)
        batched = record("decode_batch")
        assert batched["shared_between_sessions"] == 0
        for reply in replies:
            measured = reply["ok"]["telemetry"]["session_allocated_bytes"]
            assert (
                measured == batched["private_by_domain"][reply["id"]]
                and sum(measured.values()) > 0
            )
        for ident in ids:
            worker.release_session(ident)
    return dict(
        restored_equals_uninterrupted=True,
        session_mib=plan["session_mib"],
        restore_placement=placement,
        device=plan["compute"],
        schema=worker.load_report["state_schema_sha256"],
        timeline=timeline,
        output=row["output"],
    )


def deployment_cases(models, bases):
    text, decision = models / "Qwen3.5-0.8B", models / "kev-0.8b"

    def catalog(folders, *flags):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    *folders,
                    "--bases",
                    bases,
                    "--context",
                    "512",
                    "--chunk",
                    "12",
                    "--decode-batch",
                    "4",
                    *flags,
                ]
            )
        )["plans"]

    page_flags = [
        "--kv-page-tokens",
        "8",
        "--kv-pool-mib",
        "64",
        "--prefix-cache-mib",
        "104",
        "--prefix-share-scope",
        "local-regression",
    ]
    cases = {}
    for label, flags in [("dense", []), ("paged", page_flags)]:
        for plan in catalog([text, decision], "--gpu-only", *flags):
            cases[f"{label}-{plan['model']}"] = plan
    (cases["int8"],) = catalog(
        [text], "--gpu-only", *page_flags, "--kv-format", "int8-token-head"
    )
    candidates = catalog([text], "--gpu-layers", "12", *page_flags)
    (cases["mixed"],) = [plan for plan in candidates if len(plan["compute"]) == 2]
    paged = cases["paged-Qwen3.5-0.8B"]
    cases["tight"] = dict(paged, session_mib={paged["compute"][0]: 19})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("models", "bases", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    results = {}
    for name, plan in deployment_cases(args.models, args.bases).items():
        results[name] = execute(plan, plan["options"].get("prefix_share_scope"))
        gc.collect()
        import torch

        torch.cuda.empty_cache()
    baseline = results["dense-Qwen3.5-0.8B"]["output"]
    for run in results.values():
        output = run["output"]
        if "logp" in output:
            assert output["ids"] == baseline["ids"]
            error = max(
                abs(a - b)
                for a, b in zip(output["logp"], baseline["logp"], strict=True)
            )
            assert error <= 0.125
            run["max_selected_logp_error_vs_dense"] = error
        else:
            assert output["option_index"] == 1
    assert "empty_pool_refusal" in results["tight"]["timeline"]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
