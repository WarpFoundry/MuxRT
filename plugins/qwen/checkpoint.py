"""Local session migration at completed execution boundaries using safetensors and JSON."""

import hashlib
import json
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
    state = session["state"]
    if state is not None:
        at, blocks, history = state
        for i, block in enumerate(blocks):
            for j, t in enumerate(block):
                tensors[f"b.{i}.{j}"] = t
        meta["cache"] = [at, [len(b) for b in blocks], history]
    for i, t in enumerate(session["hidden"]):
        tensors[f"h.{i}"] = t
    data = dict(
        format=1,
        id=ident,
        identity=identity(worker),
        session=meta,
        hidden=len(session["hidden"]),
    )
    staged, placement = worker.graph.transfers.place_group(
        tensors, dict.fromkeys(tensors, "cpu"), "checkpoint_export",
        {} if staging_bytes is None else {"cpu": staging_bytes},
    )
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
    ):
        raise ValueError("incompatible session checkpoint")
    s = data["session"]
    if (
        s["task"] not in worker.plan["tasks"]
        or len(s["ids"]) + s["limit"] > worker.plan["context"]
    ):
        raise ValueError("session does not fit destination")
    tensors = load_file(folder / "state.safetensors")
    targets = {f"h.{i}": worker.device for i in range(data["hidden"])}
    cache = s.pop("cache", None)
    if cache is not None:
        at, counts, history = cache
        if len(counts) != len(worker.graph.placement):
            raise ValueError("invalid cache depth")
        for i, n in enumerate(counts):
            targets.update({f"b.{i}.{j}": worker.graph.placement[i] for j in range(n)})
    if tensors.keys() != targets.keys():
        raise ValueError("checkpoint tensors disagree with the session layout")
    payload = sum(t.numel() * t.element_size() for t in tensors.values())
    if staging_bytes is not None and payload > staging_bytes:
        raise ValueError("checkpoint exceeds staging allowance")
    domains = {"cpu": "cpu:0", "cuda": worker.accelerator}
    quota = worker.plan.get("session_mib", {})
    limits = {device: quota.get(domain, 0) * 1048576 for device, domain in domains.items()} if "session_mib" in worker.plan else {}
    placed, placement = worker.graph.transfers.place_group(tensors, targets, "checkpoint_restore", limits)
    state = None if cache is None else (
        at, [[placed[f"b.{i}.{j}"] for j in range(n)] for i, n in enumerate(counts)], history
    )
    s.update(state=state, hidden=[placed[f"h.{i}"] for i in range(data["hidden"])])
    if worker.device == "cuda":
        worker.torch.cuda.synchronize()
    worker.sessions[ident] = s
    return dict(placement=placement, restore_ms=(perf_counter() - start) * 1000)
