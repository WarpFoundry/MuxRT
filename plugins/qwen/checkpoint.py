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


def export(worker, ident, destination):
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
                tensors[f"b.{i}.{j}"] = worker.graph.transfers.move(t, "cpu", "checkpoint_export").contiguous().clone()
        meta["cache"] = [at, [len(b) for b in blocks], history]
    for i, t in enumerate(session["hidden"]):
        tensors[f"h.{i}"] = worker.graph.transfers.move(t, "cpu", "checkpoint_export").contiguous().clone()
    data = dict(
        format=1,
        id=ident,
        identity=identity(worker),
        session=meta,
        hidden=len(session["hidden"]),
    )
    save_file(tensors, folder / "state.safetensors")
    (folder / "state.json").write_text(json.dumps(data))
    return dict(
        bytes=sum(p.stat().st_size for p in folder.iterdir()),
        export_ms=(perf_counter() - start) * 1000,
    )


def restore(worker, ident, source):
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
    state = None
    if "cache" in s:
        at, counts, history = s.pop("cache")
        if len(counts) != len(worker.graph.placement):
            raise ValueError("invalid cache depth")
        state = (
            at,
            [
                [worker.graph.transfers.move(tensors[f"b.{i}.{j}"], worker.graph.placement[i], "checkpoint_restore") for j in range(n)]
                for i, n in enumerate(counts)
            ],
            history,
        )
    s.update(
        state=state,
        hidden=[worker.graph.transfers.move(tensors[f"h.{i}"], worker.device, "checkpoint_restore") for i in range(data["hidden"])],
    )
    if worker.device == "cuda":
        worker.torch.cuda.synchronize()
    worker.sessions[ident] = s
    return dict(restore_ms=(perf_counter() - start) * 1000)
