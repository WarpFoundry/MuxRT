"""Validate explicit static region offers against an inert normalized graph."""
import hashlib
import json
from pathlib import Path

from .ir import _digest, _file_chunks, _package, _read_base


def collapse(graph, sources, plan):
    fields = {"version", "graph_sha256", "weights_sha256", "library_sha256", "regions"}
    if (set(plan) != fields or type(plan["version"]) is not int or plan["version"] != 1
            or plan["graph_sha256"] != _digest(graph)
            or not isinstance(plan["regions"], list) or not plan["regions"]):
        raise ValueError("invalid native region plan or graph identity")
    nodes = {f"n{i}": node for i, node in enumerate(graph["nodes"])}
    if not nodes or nodes["n0"]["op"] != "input":
        raise ValueError("expected a matrix graph")
    protected = {k for k, node in nodes.items() if node["op"] == "native"}
    claimed, hidden, calls = set(), set(), {}
    for region in plan["regions"]:
        if not isinstance(region, dict) or set(region) != {"nodes", "inputs", "operation"}:
            raise ValueError("expected named native region")
        ids = region["nodes"]
        if (not isinstance(ids, list) or not ids or any(type(k) is not str or k not in nodes for k in ids)
                or "n0" in ids or claimed.intersection(ids)
                or ids != sorted(set(ids), key=lambda k: int(k[1:]))):
            raise ValueError("invalid, overlapping or unordered native region")
        if protected.intersection(ids):
            raise ValueError("cannot replace an existing native call")
        claimed.update(ids)
        members = set(ids)
        needed = {ids[-1]}
        for k in reversed(ids):
            if k not in needed:
                raise ValueError("disconnected native region")
            needed.update(nodes[k]["args"])
        inputs = region["inputs"]
        if (not isinstance(inputs, list) or not 1 <= len(inputs) <= 16
                or any(type(k) is not str for k in inputs)
                or len(set(inputs)) != len(inputs) or set(inputs) != needed - members):
            raise ValueError("native region input mismatch")
        hidden.update(ids[:-1])
        calls[ids[-1]] = dict(op="native", operation=region["operation"], args=inputs,
                              shape=nodes[ids[-1]]["shape"])
    refs = {k: k for k in graph["constants"]}
    result = []
    for key, node in nodes.items():
        if key in hidden:
            continue
        node = calls.get(key, node)
        if any(k not in refs for k in node["args"]):
            raise ValueError("native region hides a live value or has an invalid dependency")
        result.append(dict(node, args=[refs[k] for k in node["args"]]))
        refs[key] = f"n{len(result)-1}"
    return dict(graph, nodes=result), {new: sources[old] for old, new in refs.items()}


def apply_regions(base, destination, worker, plan, library, batch_size=1):
    package, graph, sources = _read_base(base, plan)
    if batch_size != 1 and "row_range" not in graph:
        raise ValueError("native batching requires bounded rows")
    if any(node["op"] == "native" for node in graph["nodes"]):
        # Never load executable code from the base. Pin existing operations to
        # their original library and stage only the caller's verified copy.
        with (package/"graph_ops.so").open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt = json.loads((Path(base)/"mapping.json").read_bytes()).get("native_plan")
        if (not isinstance(receipt, dict) or receipt.get("library_sha256") != identity
                or plan.get("library_sha256") != identity):
            raise ValueError("existing native calls require the same library")
    rewritten, mapping = collapse(graph, sources, plan)
    _package(rewritten, mapping, _file_chunks(package/"weights.bin"), destination, worker,
             None, batch_size, native=(library, plan))
