"""Shared lowering for dense, static rank-two BF16 graphs. No framework imports."""
from collections import Counter
import hashlib
import json
import math
import struct
from pathlib import Path
import shutil


def scratch_bytes(nodes, sizes):
    """Bound scratch with the worker's stack policy, including duplicate reads."""
    uses = Counter(arg for node in nodes for arg in node["inputs"])
    free, slots, bound = [], [], {}
    for node in nodes:
        name = node["id"]
        if name in sizes:
            if not free:
                free.append(len(slots))
                slots.append(0)
            slot = bound[name] = free.pop()
            slots[slot] = max(slots[slot], sizes[name])
        # Input and output storage must coexist until the kernel returns.
        for arg in node["inputs"]:
            uses[arg] -= 1
            if not uses[arg] and arg in bound:
                free.append(bound.pop(arg))
        if not uses[name] and name in bound:
            free.append(bound.pop(name))
    return sum(slots)


class Graph:
    def __init__(self):
        self.shapes = {}
        self.weights = bytearray()
        self.constants = {}
        self.nodes = []
        self.sources = {}
        self.vectors = set()

    def define(self, name, shape, source):
        if (len(shape) != 2 or any(type(d) is not int or not 0 < d <= 262144 for d in shape)
                or math.prod(shape) > 1 << 30):
            raise ValueError(f"{source}: expected a static matrix, got {shape}")
        self.shapes[name] = list(shape)
        self.sources[name] = source
        return name

    def weight(self, source, shape, data):
        vector = len(shape) == 1
        if vector:
            shape = [1, *shape]
        name = self.define(f"w{len(self.constants)}", shape, source)
        if vector:
            self.vectors.add(name)
        if len(data) != shape[0]*shape[1]*2:
            raise ValueError(f"{source}: wrong BF16 extent")
        self.constants[name] = dict(offset=len(self.weights), shape=list(shape))
        self.weights.extend(data)
        return name

    def input(self, source, shape):
        if self.nodes:
            raise ValueError("expected one graph input")
        return self.emit(source, "input", [], shape)

    def embedding(self, source, weight, length):
        if self.nodes or weight not in self.constants:
            raise ValueError("expected an immutable embedding at graph entry")
        return self.emit(source, "embedding", [weight], [length, self.shapes[weight][1]])

    def emit(self, source, op, args, shape=None, **attrs):
        name = f"n{len(self.nodes)}"
        if any(x in self.vectors and (op != "rms" or i != 1) for i, x in enumerate(args)):
            raise ValueError(f"{source}: vectors are only supported as RMS scales")
        if op not in ("input", "embedding"):
            a = self.shapes[args[0]]
            if op == "linear":
                b = self.shapes[args[1]]
                if args[1] not in self.constants or a[1] != b[1] or a[0] > 65535:
                    raise ValueError(f"{source}: expected [out,in] projection")
                shape = [a[0], b[0]]
            elif op == "rms":
                if type(attrs.get("eps")) not in (float, int):
                    raise ValueError(f"{source}: expected numeric epsilon")
                eps = struct.unpack("f", struct.pack("f", attrs["eps"]))[0]
                if (not math.isfinite(eps) or eps <= 0 or args[1] not in self.constants
                        or self.shapes[args[1]] != [1, a[1]]):
                    raise ValueError(f"{source}: invalid RMS normalization")
                attrs["eps"] = eps
                shape = a
            elif op == "rotary":
                table = self.shapes[args[1]]
                if (table[0] != a[0] or table[1] % 2 or a[1] % table[1] or
                        any(x not in self.constants or self.shapes[x] != table for x in args[1:])):
                    raise ValueError(f"{source}: invalid rotary tables")
                shape = a
            elif op == "causal_gqa":
                width = attrs["width"]
                kv = self.shapes[args[1]]
                if (type(width) is not int or not 1 <= width <= 256 or kv[1] % width or
                        a[1] % kv[1] or a[0] != kv[0] or kv != self.shapes[args[2]] or
                        a[0] > 8192 or any(x in self.constants for x in args)):
                    raise ValueError(f"{source}: incompatible causal attention")
                shape = a
            elif op == "matmul":
                b = self.shapes[args[1]]
                if a[1] != b[0]:
                    raise ValueError(f"{source}: incompatible matrix product")
                shape = [a[0], b[1]]
            elif op == "transpose":
                shape = a[::-1]
            elif op in ("add", "mul", "relu", "softmax", "silu"):
                if any(self.shapes[x] != a for x in args):
                    raise ValueError(f"{source}: broadcasting unsupported")
                shape = a
            else:
                raise ValueError(f"{source}: unsupported op {op}")
        self.define(name, shape, source)
        self.nodes.append(dict(op=op, args=args, shape=list(shape), **attrs))
        return name

    def finish(self, result):
        # Slice back from the actual output. Number live weights by first
        # consumer so initializer serialization order cannot affect placement.
        live = {result}
        for i in reversed(range(len(self.nodes))):
            if f"n{i}" in live:
                live.update(self.nodes[i]["args"])
        if "n0" not in live:
            raise ValueError("output must depend on the graph input")
        out, refs = Graph(), {}
        for i, node in enumerate(self.nodes):
            old = f"n{i}"
            if old not in live:
                continue
            for x in node["args"]:
                if x in self.constants and x not in refs:
                    offset = self.constants[x]["offset"]
                    rows, cols = self.shapes[x]
                    data = memoryview(self.weights)[offset:offset+rows*cols*2]
                    refs[x] = out.weight(self.sources[x], self.shapes[x], data)
            args = [refs[x] for x in node["args"]]
            attrs = {k: node[k] for k in ("eps", "width") if k in node}
            refs[old] = out.emit(self.sources[old], node["op"], args, node["shape"], **attrs)
        return out

    def identity(self):
        ir = dict(version=1, dtype="bf16", constants=self.constants, nodes=self.nodes)
        return dict(graph_sha256=hashlib.sha256(json.dumps(ir, sort_keys=True).encode()).hexdigest(),
                    weights_sha256=hashlib.sha256(self.weights).hexdigest())

    def package(self, destination, worker, *, plan=None, batch_size=1):
        ir = dict(version=1, dtype="bf16", constants=self.constants, nodes=self.nodes)
        nodes = [dict(id=f"n{i}", op=f"{n['op']}.{i}", reads=[],
                      inputs=[x for x in n["args"] if x not in self.constants])
                 for i, n in enumerate(self.nodes)]
        groups, states = [], {}
        entry = "forward"
        greedy = False
        views = {}
        folded = set()
        if plan is not None:
            if not isinstance(plan, dict) or type(plan.get("version")) is not int or plan["version"] != 1:
                raise ValueError("unsupported prefix plan version")
            for key, digest in self.identity().items():
                if plan.get(key) != digest:
                    raise ValueError(f"prefix plan mismatch: {key}")
            if "generation" in plan:
                first, last = self.nodes[0], self.nodes[-1]
                if (plan["generation"] != "greedy" or first["op"] != "embedding"
                        or last["shape"] != [first["shape"][0], self.shapes[first["args"][0]][0]]):
                    raise ValueError("expected embedding and matching vocabulary logits")
                greedy = True
                ir["generation"] = "greedy"
            axes, history, fallback = (plan.get(k) for k in ("axes", "history", "fallback"))
            if (not isinstance(axes, list) or len(axes) != len(nodes)
                    or not all(isinstance(x, str) for x in axes)
                    or not isinstance(history, list) or not all(isinstance(x, str) for x in history)
                    or len(set(history)) != len(history) or set(history) - {n["id"] for n in nodes}
                    or "fallback" not in plan
                    or (fallback is not None and (not isinstance(fallback, str) or not fallback or history))
                    or (fallback is None and (nodes[-1]["id"] in history) == greedy)):
                raise ValueError("invalid prefix plan layout")
            entry = "replay" if fallback is not None else "append"
            ir["prefix"] = dict(axes=axes, fallback=fallback)
            if "key_views" in plan:
                views = plan["key_views"]
                allowed = {f"n{i}": n["args"][0] for i, n in enumerate(self.nodes)
                           if n["op"] == "transpose" and axes[i] == "keys"}
                if (entry != "append" or not isinstance(views, dict) or not views or
                        any(key not in allowed or allowed[key] != src or key in history or src not in history
                            for key, src in views.items())):
                    raise ValueError("invalid key views")
                ir["prefix"]["key_views"] = views
            if "silu_mul" in plan:
                pairs = plan["silu_mul"]
                if not isinstance(pairs, dict) or not pairs:
                    raise ValueError("invalid gate plan")
                indices = {n["id"]: i for i, n in enumerate(nodes)}
                uses = Counter(arg for n in self.nodes for arg in n["args"])
                for consumer, gate in pairs.items():
                    if not isinstance(gate, str) or consumer not in indices or gate not in indices:
                        raise ValueError("unknown gate node")
                    i, j = indices[consumer], indices[gate]
                    args = self.nodes[i]["args"]
                    if (j >= i or self.nodes[i]["op"] != "mul" or self.nodes[j]["op"] != "silu"
                            or gate not in args or uses[gate] != 1 or gate in history):
                        raise ValueError("invalid gate dependency")
                    source, = self.nodes[j]["args"]
                    other = args[1] if args[0] == gate else args[0]
                    if (source not in indices or other not in indices or other == source
                            or any(axes[indices[x]] != "rows" for x in (source, gate, other, consumer))):
                        raise ValueError("invalid gate inputs")
                    nodes[i].update(op=f"silu_mul.{i}", inputs=[source, other])
                    folded.add(gate)
                ir["prefix"]["silu_mul"] = pairs
        page_rows = 16
        prefill = 1
        if plan is not None and "prefill_rows" in plan:
            prefill = plan["prefill_rows"]
            if (not greedy or entry != "append" or type(prefill) is not int or
                    not 1 <= prefill <= min(512, first["shape"][0])):
                raise ValueError("invalid prefill_rows for generation plan")
            ir["prefix"]["prefill_rows"] = prefill
        if plan is not None and "last_logits" in plan:
            if (not greedy or entry != "append" or last["op"] != "linear" or
                    plan["last_logits"] != nodes[-1]["id"] or axes[-1] != "rows"):
                raise ValueError("invalid terminal projection")
            ir["prefix"]["last_logits"] = plan["last_logits"]
        if entry == "append" or greedy:
            ir["prefix"]["page_rows"] = page_rows

        def bind_pages(node, rows, row_bytes, dtype):
            name = node["id"]
            pages = (rows+page_rows-1)//page_rows
            size = page_rows*row_bytes
            states[name] = dict(group=len(groups), recovery="replay")
            groups.append(dict(kind="recurrent", layers=1, dtype=dtype, bytes_per_token=0,
                               bytes_per_seq=pages*(size+8), format=f"paged-rows-v1-{page_rows}-{name}"))
            node.update(reads=[name], write=name)
            return pages*((size+255)//256*256) + (pages*8+255)//256*256

        workspace = 0
        scratch = {}
        for index, (node, source) in enumerate(zip(nodes, self.nodes, strict=True)):
            rows, cols = source["shape"]
            name = node["id"]
            if name in views or name in folded:
                continue
            node["inputs"] = [views.get(arg, arg) for arg in node["inputs"]]
            if entry == "append" and name in history:
                # Logical K transpose is stored as contiguous token vectors.
                if axes[index] == "keys":
                    rows, cols = cols, rows
                workspace += bind_pages(node, rows, cols*2, "bf16")
            else:
                size = (prefill if entry == "append" else rows)*cols*2
                scratch[name] = (size+255)//256*256
        nodes = [n for n in nodes if n["id"] not in views and n["id"] not in folded]
        if greedy:
            nodes[0]["reads"].append("sample")
            sample = dict(id="sample", op="greedy", inputs=[nodes[-1]["id"]])
            workspace += bind_pages(sample, first["shape"][0], 4, "i32")
            nodes.append(sample)
        workspace += scratch_bytes(nodes, scratch)
        phase = dict(nodes=nodes, next=[] if entry == "forward" else [entry], terminal=True)
        flow = dict(entry=entry, phases={entry: phase})
        if "prefill_rows" in ir.get("prefix", {}):
            flow = dict(entry="prefill", phases={
                "prefill": dict(nodes=nodes, next=["prefill", "decode"], terminal=True),
                "decode": dict(nodes=nodes, next=["decode"], terminal=True),
            })
        execution = dict(version=1, states=states, tasks=dict(forward=flow))
        mib = 1 << 20
        if type(batch_size) is not int or not 1 <= batch_size <= 8:
            raise ValueError("expected batch size 1..8")
        target = dict(native_worker="worker", max_sessions=batch_size,
                      resident_mib={"$device": 448+(len(self.weights)+mib-1)//mib, "cpu:0": 256},
                      session_mib={"$device": (workspace+mib-1)//mib}, work_mib={"$device": 16},
                      worker_options=dict(graph=ir), execution_plan=execution)
        if batch_size > 1:
            if not greedy or "prefill_rows" not in ir["prefix"]:
                raise ValueError("projection batching requires incremental generation")
            if not any(n["op"] == "linear" and n["args"][0] not in self.constants
                       and self.shapes[n["args"][0]][1] % 16 == 0 and n["shape"][1] % 16 == 0
                       and self.constants[n["args"][1]]["offset"] % 4 == 0 for n in self.nodes):
                raise ValueError("no batchable graph projections")
            target.update(step_batch={"forward": batch_size}, open_batch=["forward"])
        if groups:
            target["state_spec"] = dict(groups=groups)
        manifest = dict(abi=1, model="graph", tasks=["forward"], targets=dict(cuda=target),
                        files=["weights.bin", "worker"])
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        folder = destination/"package"
        folder.mkdir()
        shutil.copy2(worker, folder/"worker")
        (folder/"weights.bin").write_bytes(self.weights)

        def write(path, value):
            path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"))+"\n")

        write(folder/"muxrt_model.json", manifest)
        write(destination/"deploy.json", dict(models=[dict(path="package", device="gpu", prewarm=False)]))
        write(destination/"mapping.json", dict(sources=self.sources,
              graph_sha256=hashlib.sha256(json.dumps(ir, sort_keys=True).encode()).hexdigest(),
              weights_sha256=hashlib.sha256(self.weights).hexdigest()))
