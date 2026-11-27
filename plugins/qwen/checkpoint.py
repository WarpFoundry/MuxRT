"""Local session migration at completed execution boundaries using safetensors and JSON."""

from collections import Counter
import hashlib
import json
import torch
from pathlib import Path
from time import perf_counter
from safetensors.torch import load_file, save_file


def identity(worker):
    opts = worker.plan["options"]
    # Local identity is conservative: require the same immutable files on this host.
    files = set()
    for name in (
        "weights",
        "variant",
        "adapter",
        "head",
        "tokenizer",
        "chat_template",
        "engram",
        "library",
    ):
        if name not in opts:
            continue
        path = Path(opts[name]).resolve()
        if path.is_file():
            files.add(path)
        else:
            files.update(
                p
                for p in path.iterdir()
                if p.is_file()
                and (
                    p.suffix in {".json", ".safetensors", ".jinja", ".pt", ".txt"}
                    or p.name == "source-revision"
                )
            )
    if opts.get("mlp_operator"):
        files.add(Path(opts["mlp_operator"]["path"]).resolve())
    entries = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(files)]
    return hashlib.sha256(
        json.dumps([entries, opts.get("mlp_operator")]).encode()
    ).hexdigest()


def export(worker, ident, destination, staging_bytes=None):
    start = perf_counter()
    folder = Path(destination)
    session = worker.sessions[ident]
    meta = {k: v for k, v in session.items() if k not in ("state", "hidden")}
    tensors = {}
    paged = {}
    state = session["state"]
    if state is not None:
        at, blocks, history = state
        counts = []
        for i, block in enumerate(blocks):
            if worker.graph.paged_layer(i):
                paged[i] = block
                counts.append(len(worker.graph.layers[i]["states"]))
                continue
            counts.append(len(block))
            for j, t in enumerate(block):
                tensors[f"b.{i}.{j}"] = t
        meta["cache"] = [at, counts, history]
    for i, t in enumerate(session["hidden"]):
        tensors[f"h.{i}"] = t
    data = dict(
        format=1,
        id=ident,
        identity=identity(worker),
        session=meta,
        state_schema_sha256=worker.load_report["state_schema_sha256"],
        hidden=len(session["hidden"]),
    )
    page_payload = 0
    page_storage = Counter()
    for i,table in paged.items():
        page_payload += worker.graph.layer_page_bytes[i] // worker.graph.pages.width * table.length
        for page in table.pages:
            page_storage[str(page.tensor.device)] += page.tensor.untyped_storage().nbytes()
    payload = page_payload + sum(t.numel() * t.element_size() for t in tensors.values())
    if staging_bytes is not None and payload > staging_bytes:
        raise ValueError(f"checkpoint_export needs {payload} bytes in cpu, allowance {staging_bytes}")
    staged, placement = worker.graph.transfers.place_group(
        tensors, dict.fromkeys(tensors, "cpu"), "checkpoint_export", {}
    )
    for i, table in paged.items():
        for j, tensor in enumerate(worker.graph.pages.export(table, worker.graph.transfers)):
            staged[f"b.{i}.{j}"] = tensor
    placement["destination_bytes"]["cpu"] = payload
    placement["source_storage_bytes"] = dict(Counter(placement["source_storage_bytes"]) + page_storage)
    save_file(staged, folder / "state.safetensors")
    (folder / "state.json").write_text(json.dumps(data))
    return dict(
        placement=placement,
        bytes=sum(p.stat().st_size for p in folder.iterdir()),
        export_ms=(perf_counter() - start) * 1000,
    )


def restore(worker, ident, source, staging_bytes=None):
    start = perf_counter()
    folder = Path(source)
    if ident in worker.sessions:
        raise ValueError("session already exists")
    data = json.loads((folder / "state.json").read_text())
    if (
        data["format"] != 1
        or data["id"] != ident
        or data["identity"] != identity(worker)
        or data.get("state_schema_sha256",worker.load_report["state_schema_sha256"]) != worker.load_report["state_schema_sha256"]
    ):
        raise ValueError("incompatible session checkpoint")
    s = data["session"]
    if (
        s["task"] not in worker.plan["tasks"]
        or len(s["ids"]) + s["limit"] > worker.plan["context"]
    ):
        raise ValueError("session does not fit destination")
    worker.check_page_admission(s)
    tensors = load_file(folder / "state.safetensors")
    targets = {f"h.{i}": worker.device for i in range(data["hidden"])}
    cache = s.pop("cache", None)
    if cache is not None:
        at, counts, history = cache
        if len(counts) != len(worker.graph.placement):
            raise ValueError("invalid cache depth")
        dtypes = {"BF16":torch.bfloat16,"F16":torch.float16,"F32":torch.float32,"I8":torch.int8}
        for i, n in enumerate(counts):
            specs = worker.graph.layers[i]["states"]
            if n != len(specs):
                raise ValueError(f"invalid checkpoint state count in layer {i}")
            for j,spec in enumerate(specs):
                t = tensors.get(f"b.{i}.{j}")
                shape = tuple(at if axis == "positions" else axis for axis in spec["shape"])
                if t is None or t.shape != shape or t.dtype != dtypes[spec["dtype"]]:
                    raise ValueError(f"invalid checkpoint state for layer {i} {spec['role']}")
            targets.update({f"b.{i}.{j}": worker.graph.placement[i] for j in range(n)})
    if tensors.keys() != targets.keys():
        raise ValueError("checkpoint tensors disagree with the session layout")
    payload = sum(t.numel() * t.element_size() for t in tensors.values())
    if staging_bytes is not None and payload > staging_bytes:
        raise ValueError("checkpoint exceeds staging allowance")
    domains = {"cpu": "cpu:0", "cuda": worker.accelerator}
    quota = worker.plan.get("session_mib", {})
    limits = {device: quota.get(domain, 0) * 1048576 for device, domain in domains.items()} if "session_mib" in worker.plan else {}
    page_layers = {}
    pooled = Counter()
    if cache is not None:
        for i, count in enumerate(counts):
            if not worker.graph.paged_layer(i):
                continue
            keys = [f"b.{i}.{j}" for j in range(count)]
            device = worker.graph.placement[i]
            width = worker.graph.pages.width
            pooled[device] += ((at + width - 1) // width) * worker.graph.layer_page_bytes[i]
            page_layers[i] = [tensors[key] for key in keys]
            for key in keys:
                del targets[key]
    if pooled:
        needed = sum(pooled.values())
        pool = worker.graph.pages
        if worker.elastic_cache and worker.prefixes and needed <= pool.maximum:
            growth = pool.growth_mib(needed)
            if growth <= worker.prefixes.revocable_mib():
                worker.use_idle_prefix_quota(growth)
        if needed > pool.budget:
            raise ValueError(f"checkpoint_restore needs {needed} KV page bytes, pool quota {pool.budget}")
    placed, placement = worker.graph.transfers.place_group(
        {key: tensors[key] for key in targets}, targets, "checkpoint_restore", limits
    )
    placement["source_storage_bytes"] = {"cpu": payload}
    private = placement["destination_bytes"]
    placement["private_destination_bytes"] = private
    placement["pooled_destination_bytes"] = dict(pooled)
    placement["destination_bytes"] = dict(Counter(private) + pooled)
    state = None
    if cache is not None:
        blocks = []
        for i, count in enumerate(counts):
            if i in page_layers:
                k,v,*scales = page_layers[i]
                table = worker.graph.pages.restore(k,v,worker.graph.placement[i],worker.graph.transfers,scales)
                blocks.append(table)
            else:
                blocks.append([placed[f"b.{i}.{j}"] for j in range(count)])
        state = at, blocks, history
    s.update(state=state, hidden=[placed[f"h.{i}"] for i in range(data["hidden"])])
    if worker.device == "cuda":
        worker.torch.cuda.synchronize()
    worker.sessions[ident] = s
    return dict(placement=placement, restore_ms=(perf_counter() - start) * 1000)
