"""Build the static DDPM worker descriptor from an exported FP32 denoiser."""
import hashlib
from dataclasses import dataclass
import json

import numpy as np
from safetensors.numpy import load_file


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Ref:
    index: int
    rank: int


@dataclass(frozen=True)
class Weight:
    name: str
    shape: tuple


@dataclass(frozen=True)
class View:
    kind: str
    source: object


def expand(x, axis):
    if axis == 2:
        check((isinstance(x, Ref) and x.rank == 2) or
              (isinstance(x, Weight) and len(x.shape) == 2), "expected matrix to expand")
        return View("axis2", x)
    check(axis == 3 and isinstance(x, View) and x.kind == "axis2", "unsupported unsqueeze")
    return View("spatial", x.source)


class Graph:
    def __init__(self, checkpoint):
        self.params = load_file(checkpoint/"diffusion_pytorch_model.safetensors")
        self.used = set()
        self.nodes = [{"op": "sample"}, {"op": "code"}]
        self.cache = {}

    def weight(self, key, array):
        name = key.removeprefix("model.")
        ref = self.params[name]
        check(array.dtype == ref.dtype == np.float32 and ref.shape == array.shape
              and array.tobytes() == ref.tobytes(), f"checkpoint mismatch for {name}")
        return Weight(name, array.shape)

    def emit(self, op, *args, **fields):
        check(all(isinstance(i, Ref) for i in args), f"invalid {op} edge")
        rank = args[0].rank
        expected = [4, 2] if op == "bias" else [rank if op in ("project", "silu") else 4]*len(args)
        check([x.rank for x in args] == expected, f"wrong rank for {op}")
        args = tuple(x.index for x in args)
        key = op, args, tuple(fields.items())
        if key not in self.cache:
            self.cache[key] = len(self.nodes)
            self.nodes.append(dict(op=op, inputs=args, **fields))
        return Ref(self.cache[key], rank)

    def pair(self, w, b):
        check(isinstance(w, Weight) and isinstance(b, Weight) and w.name.endswith(".weight")
              and b.name == w.name[:-6]+"bias" and b.shape == w.shape[:1], "unpaired parameters")
        self.used.update((w.name, b.name))
        return w.name[:-7]

    def project(self, x, w, b, stride=None, pads=None, kernel_shape=None):
        source = x.source if isinstance(x, View) else x
        check(isinstance(source, Ref) and source.rank == (2 if stride is None else 4),
              "wrong projection input rank")
        if stride is None:
            check(isinstance(w, Weight) and len(w.shape) == 2, "expected linear weight")
            kernel, step = 0, 1
        else:
            if isinstance(w, View):
                check(w.kind == "spatial" and isinstance(w.source, Weight)
                      and len(w.source.shape) == 2, "bad pointwise projection")
                w, kernel = w.source, 0
            else:
                check(isinstance(w, Weight) and w.shape[2:] in ((1, 1), (3, 3)), "bad convolution")
                kernel = w.shape[2]
            check(kernel_shape is None or kernel_shape == [kernel or 1]*2, "bad kernel shape")
            if isinstance(x, View):
                check(x.kind == "pad" and kernel == 3 and stride == [2, 2] and pads == [0]*4,
                      "bad downsample")
                x, step = x.source, 2
            else:
                check(stride == [1, 1] and pads == [kernel//2]*4, "unsupported stride or padding")
                step = 1
        return self.emit("project", x, name=self.pair(w, b), channels=w.shape[0],
                         kernel=kernel, stride=step, activate=False)

    def norm(self, x, w, b):
        return self.emit("norm", x, name=self.pair(w, b), activate=False)

    def add(self, x, y):
        if isinstance(y, View) and y.kind == "spatial":
            return self.emit("bias", x, y.source)
        return self.emit("add", x, y)

    def finish(self, output):
        # Match only operations implemented by the worker. Preserve shared
        # producers when a consumer needs the unmodified result as well.
        result, ids, visited = [], {0: 0, 1: 1}, set()

        def visit(index):
            if index in ids:
                return ids[index]
            node = self.nodes[index].copy()
            visited.add(index)
            if node["op"] == "silu":
                src, = node["inputs"]
                visited.add(src)
                node = self.nodes[src].copy()
                check(node["op"] in ("norm", "project"), "unsupported activation")
                node["activate"] = True
            if node["op"] == "add":
                skip, src = node["inputs"]
                visited.add(src)
                node = self.nodes[src].copy()
                check(node["op"] == "project", "expected projected residual")
                node["inputs"] += (skip,)
            if node["op"] == "norm":
                src, = node["inputs"]
                if self.nodes[src]["op"] == "bias":
                    visited.add(src)
                    node["inputs"] = self.nodes[src]["inputs"]
            check(node["op"] in ("norm", "project", "attention", "concat", "nearest"), "unsupported node")
            node["inputs"] = [visit(i) for i in node["inputs"]]
            result.append(node)
            ids[index] = len(result)+1
            return ids[index]

        check(isinstance(output, Ref) and output.rank == 4, "expected noise output")
        visit(output.index)
        check(len(visited) == len(self.nodes)-2 and result and self.used == self.params.keys(),
              "unreachable nodes or missing weights")
        return result


SHAPES = {"sample": (1, 3, 32, 32), "code": (1, 128)}


def from_torch(path, g):
    import torch
    lib = torch.library.Library("denoise", "FRAGMENT")
    if not hasattr(torch.ops.denoise, "attention"):
        lib.define("attention(Tensor q, Tensor k, Tensor v) -> Tensor")
    p = torch.export.load(path)
    specs = {s.arg.name: s for s in p.graph_signature.input_specs}
    values = {}
    for n in p.graph.nodes:
        if n.op == "placeholder":
            spec = specs[n.name]
            if spec.kind.name == "PARAMETER":
                values[n] = g.weight(spec.target, p.state_dict[spec.target].detach().numpy())
            else:
                meta = n.meta["val"]
                check(spec.kind.name == "USER_INPUT" and meta.dtype == torch.float32
                      and tuple(meta.shape) == SHAPES[n.name], "bad graph input")
                values[n] = Ref(list(SHAPES).index(n.name), len(meta.shape))
            continue
        args = torch.fx.map_arg(n.args, values.__getitem__)
        if n.op == "output":
            out, = torch.utils._pytree.tree_leaves(args)
            return g.finish(out)
        op = str(n.target)
        check(n.op == "call_function" and (not n.kwargs or op in
              ("aten.ones.default", "aten._assert_tensor_metadata.default")), f"unsupported {n}")
        match op, args:
            case "aten.ones.default", ([1],) if n.kwargs.get("dtype") == torch.float32:
                value = "one"
            case "aten.mul.Tensor", (Ref(1, 2), "one"):
                value = Ref(1, 2)
            case "aten._assert_tensor_metadata.default", (Ref(1, 2),) if n.kwargs.get("dtype") == torch.float32:
                value = None
            case "aten.to.dtype", (Ref(1, 2), torch.float32):
                value = Ref(1, 2)
            case "aten.linear.default", (x, w, b):
                value = g.project(x, w, b)
            case "aten.conv2d.default", (x, w, b, *extra) if len(extra) <= 2:
                stride, pad = extra + [[1, 1], [0, 0]][len(extra):]
                value = g.project(x, w, b, list(stride), list(pad)*2)
            case "aten.group_norm.default", (x, 32, w, b, 1e-6, False):
                value = g.norm(x, w, b)
            case "aten.silu.default", (x,):
                value = g.emit("silu", x)
            case "aten.unsqueeze.default", (x, axis):
                value = expand(x, axis)
            case "aten.add.Tensor", (x, y):
                value = g.add(x, y)
            case ("aten.dropout.default", (x, 0., False)) | ("aten.div.Tensor", (x, 1.)):
                value = x
            case "aten.pad.default", (x, [0, 1, 0, 1], "constant", 0.):
                value = View("pad", x)
            case "denoise.attention.default", (q, k, v):
                value = g.emit("attention", q, k, v)
            case "aten.cat.default", ([x, y], 1):
                value = g.emit("concat", x, y)
            case "aten.upsample_nearest2d.vec", (x, None, [2., 2.]):
                value = g.emit("nearest", x)
            case _:
                raise ValueError(f"unsupported {n.format_node()}")
        values[n] = value
    raise ValueError("missing noise output")


def from_onnx(path, g):
    import onnx
    from onnx import helper, numpy_helper
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    check([(x.domain, x.version) for x in model.opset_import] == [("", 23)]
          and not model.functions, "unsupported ONNX dialect")
    graph = model.graph
    values = {"": None}
    check([x.name for x in graph.input] == list(SHAPES), "expected sample and code")
    for i, x in enumerate(graph.input):
        t = x.type.tensor_type
        check(t.elem_type == 1 and tuple(d.dim_value for d in t.shape.dim) == SHAPES[x.name],
              "bad denoiser input")
        values[x.name] = Ref(i, len(t.shape.dim))
    for item in graph.initializer:
        values[item.name] = g.weight(item.name, numpy_helper.to_array(item))
    for n in graph.node:
        name, = n.output
        args = [values[x] for x in n.input]
        a = {i.name: helper.get_attribute_value(i) for i in n.attribute}
        op = n.op_type
        check(not n.domain, "unexpected operator domain")
        match op, args:
            case "Identity", [Weight() as w] if not a:
                value = g.weight(name, g.params[w.name])
            case "Constant", [] if list(a) == ["value"]:
                data = numpy_helper.to_array(a["value"])
                check(data.size <= 8 and data.dtype in (np.int64, np.float32), "bad constant")
                value = View("constant", data.tolist())
            case "Mul", [Ref(1, 2), View("constant", [1.])] if not a:
                value = Ref(1, 2)
            case "Cast", [Ref(1, 2)] if a == {"to": 1}:
                value = Ref(1, 2)
            case "Div", [x, View("constant", 1.)] if not a:
                value = x
            case "Gemm", [x, w, b] if {"alpha": 1., "beta": 1., **a} == {"alpha": 1., "beta": 1., "transB": 1}:
                value = g.project(x, w, b)
            case "Conv", [x, w, b]:
                stride, pads, kernel = a.pop("strides"), a.pop("pads"), a.pop("kernel_shape")
                check(a == {"dilations": [1, 1], "group": 1}, "bad Conv attributes")
                value = g.project(x, w, b, stride, pads, kernel)
            case "GroupNormalization", [x, w, b] if a == {
                "num_groups": 32, "epsilon": float(np.float32(1e-6))
            }:
                value = g.norm(x, w, b)
            case "Sigmoid", [Ref() as x] if not a:
                value = View("sigmoid", x)
            case "Mul", [x, View("sigmoid", src)] if not a and src == x:
                value = g.emit("silu", x)
            case "Reshape", [Ref(_, 4) as x, View("constant", [1, 256, -1])] if not a:
                value = View("flatten", x)
            case "Transpose", [View("flatten", x)] if a == {"perm": [0, 2, 1]}:
                value = View("sequence", x)
            case "Attention", [View("sequence", q), View("sequence", k), View("sequence", v)] if a == {
                "q_num_heads": 1, "kv_num_heads": 1
            }:
                value = View("attended", (q, k, v))
            case "Transpose", [View("attended", qkv)] if a == {"perm": [0, 2, 1]}:
                value = View("channels", qkv)
            case "Shape", [Ref(_, 4) as x] if not a:
                value = View("shape", x)
            case "Reshape", [View("channels", qkv), View("shape", x)] if not a and x == qkv[0]:
                value = g.emit("attention", *qkv)
            case "Unsqueeze", [x, View("constant", [axis])] if not a:
                value = expand(x, axis)
            case "Add", [x, y] if not a:
                value = g.add(x, y)
            case "Pad", [x, View("constant", [0, 0, 0, 0, 0, 0, 1, 1])] if not a:
                value = View("pad", x)
            case "Concat", [x, y] if a == {"axis": 1}:
                value = g.emit("concat", x, y)
            case "Resize", [x, None, View("constant", [1., 1., 2., 2.])] if a == {
                "coordinate_transformation_mode": b"asymmetric", "mode": b"nearest", "nearest_mode": b"floor"
            }:
                value = g.emit("nearest", x)
            case _:
                raise ValueError(f"unsupported ONNX node {n.name} ({op})")
        values[name] = value
    output, = graph.output
    return g.finish(values[output.name])


def apply_plan(graph, checkpoint, plan):
    scratch = isinstance(plan, dict) and plan.get("schema") == "denoiser-scratch-v1"
    fields = {"schema", "graph_sha256", "weights_sha256", "choices"}
    if scratch:
        fields.add("scratch_slots")
    check(isinstance(plan, dict) and set(plan) == fields
          and (scratch or plan["schema"] == "denoiser-implementations-v1"), "invalid implementation plan")
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    check(hashlib.sha256(canonical).hexdigest() == plan["graph_sha256"], "denoiser graph mismatch")
    with (checkpoint/"diffusion_pytorch_model.safetensors").open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == plan["weights_sha256"],
              "denoiser weights mismatch")
    if scratch:
        slots = plan["scratch_slots"]
        check(isinstance(slots, list) and 0 < len(slots) <= 2 + 2 * len(graph["nodes"]),
              "invalid scratch assignment count")
        count = 0
        for slot in slots:
            check(type(slot) is int and 0 <= slot <= count, "invalid scratch slot")
            count += slot == count
        graph["scratch_slots"] = slots.copy()
    choices = plan["choices"]
    check(isinstance(choices, list) and (scratch or choices), "missing implementation choices")
    for item in choices:
        check(isinstance(item, dict) and set(item) == {"node", "implementation"},
              "expected a node and implementation")
        index = item["node"]
        check(type(index) is int and 2 <= index < len(graph["nodes"])+2, "invalid denoiser node")
        node = graph["nodes"][index-2]
        check("implementation" not in node and isinstance(item["implementation"], str),
              "duplicate or invalid implementation")
        node["implementation"] = item["implementation"]


def build(source, checkpoint, template, plan=None):
    # Keep the installed matcher, ABI and task contract outside the exported graph.
    original = template.read_text()
    descriptor = json.loads(original)
    check("denoiser" in descriptor, "expected a denoiser plugin")
    frontend = {".onnx": from_onnx, ".pt2": from_torch}.get(source.suffix)
    check(frontend is not None, "expected .pt2 or .onnx")
    graph = dict(version=1, nodes=frontend(source, Graph(checkpoint)))
    if plan is not None:
        apply_plan(graph, checkpoint, plan)
    if descriptor["denoiser"] == graph:
        return original
    descriptor["denoiser"] = graph
    return json.dumps(descriptor, sort_keys=True, separators=(",", ":"))+"\n"
