"""Decode source dialects without importing the other framework."""
from .ir import Graph


def torch_graph(path):
    import torch

    # Deserialization needs schemas, not executable Python implementations.
    library = torch.library.Library("muxrt", "FRAGMENT")
    for schema in ("rms(Tensor x, Tensor weight, float eps) -> Tensor",
                   "group_rms(Tensor x, Tensor weight, float eps) -> Tensor",
                   "rotary(Tensor x, Tensor cos, Tensor sin) -> Tensor",
                   "causal_gqa(Tensor q, Tensor k, Tensor v, int width) -> Tensor"):
        if not hasattr(torch.ops.muxrt, schema.split("(")[0]):
            library.define(schema)
    program = torch.export.load(path)
    inputs = {i.arg.name: i for i in program.graph_signature.input_specs}
    if [i.kind.name for i in program.graph_signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    graph, refs = Graph(), {}
    tokens = None
    weights = {}
    primitives = {"muxrt.rms.default": ("rms", 2, "eps"), "muxrt.rotary.default": ("rotary", 3, None),
                  "muxrt.group_rms.default": ("rms", 2, "eps"),
                  "muxrt.causal_gqa.default": ("causal_gqa", 3, "width"),
                  "aten.linear.default": ("linear", 2, None), "aten.silu.default": ("silu", 1, None)}
    ops = {"aten.mm.default": "matmul", "aten.matmul.default": "matmul",
           "aten.add.Tensor": "add", "aten.mul.Tensor": "mul",
           "aten.relu.default": "relu", "aten.softmax.int": "softmax",
           "aten.transpose.int": "transpose", "aten.t.default": "transpose"}
    for n in program.graph.nodes:
        if n.op == "output":
            result, = torch.utils._pytree.tree_leaves(n.args)
            return graph.finish(refs[result])
        if n.op == "placeholder":
            spec = inputs[n.name]
            if spec.kind.name == "USER_INPUT":
                value = n.meta["val"]
                if value.dtype in (torch.int32, torch.int64) and value.ndim == 1:
                    if tokens is not None or graph.nodes:
                        raise ValueError("expected one token vector")
                    tokens = n
                    continue
                if tokens is not None:
                    raise ValueError("expected one token vector")
                if value.dtype != torch.bfloat16:
                    raise ValueError(f"{n.name}: expected BF16 input")
                refs[n] = graph.input(n.name, list(value.shape))
                continue
            if spec.kind.name not in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR"):
                raise ValueError(f"{n.name}: unsupported Torch input")
            value = (program.state_dict if spec.target in program.state_dict else program.constants)[spec.target]
            if value.dtype != torch.bfloat16:
                raise ValueError(f"{n.name}: expected BF16 weight")
            alias = (value.device, value.data_ptr(), tuple(value.shape), value.stride())
            if alias not in weights:
                data = value.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
                weights[alias] = graph.weight(spec.target, list(value.shape), data)
            refs[n] = weights[alias]
        elif n.op == "call_function" and str(n.target) == "aten.embedding.default":
            if (tokens is None or n.args[1] is not tokens or n.kwargs or
                    (len(n.args) > 2 and type(n.args[2]) is not int) or
                    tuple(n.args[3:]) not in ((), (False,), (False, False))):
                raise ValueError(f"{n.name}: expected plain token embedding")
            refs[n] = graph.embedding(n.name, refs[n.args[0]], tokens.meta["val"].shape[0])
        elif n.op == "call_function" and str(n.target) in primitives:
            op, count, attr = primitives[str(n.target)]
            if n.kwargs or len(n.args) != count + int(attr is not None):
                raise ValueError(f"{n.name}: unsupported {op} attributes or bias")
            attrs = {attr: n.args[-1]} if attr else {}
            if str(n.target) == "muxrt.group_rms.default":
                scale = refs[n.args[1]]
                if scale not in graph.vectors:
                    raise ValueError(f"{n.name}: expected a group RMS scale vector")
                attrs["width"] = graph.shapes[scale][1]
            refs[n] = graph.emit(n.name, op, [refs[x] for x in n.args[:count]], **attrs)
        elif n.op == "call_function" and str(n.target) in ops:
            op = ops[str(n.target)]
            args = n.args
            if n.kwargs or (op == "softmax" and args[1:] not in ((1,), (-1,))):
                raise ValueError(f"{n.name}: unsupported attributes")
            if op == "transpose" and len(args) > 1 and args[1] % 2 == args[2] % 2:
                raise ValueError(f"{n.name}: expected transposed matrix")
            size = 1 if op in ("softmax", "transpose", "relu") else 2
            if any(x not in refs for x in args[:size]) or (size == 2 and len(args) != 2):
                raise ValueError(f"{n.name}: expected matrix operands")
            refs[n] = graph.emit(n.name, op, [refs[x] for x in args[:size]])
        else:
            raise ValueError(f"{n.name}: unsupported Torch operation {n.target}")
    raise ValueError("missing Torch output")


def onnx_graph(path):
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    versions = [v.version for v in model.opset_import if v.domain == ""]
    if len(versions) != 1 or not 13 <= versions[0] <= 23 or model.functions:
        raise ValueError("expected ONNX opset 13..23")
    g = model.graph
    graph, refs = Graph(), {}
    x, = g.input
    y, = g.output
    tokens = x.type.tensor_type.elem_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
    shape = [d.dim_value for d in x.type.tensor_type.shape.dim]
    if y.type.tensor_type.elem_type != onnx.TensorProto.BFLOAT16:
        raise ValueError("expected BF16 output")
    if tokens and len(shape) != 1:
        raise ValueError("expected token vector")
    if not tokens:
        if x.type.tensor_type.elem_type != onnx.TensorProto.BFLOAT16:
            raise ValueError("expected BF16 input")
        refs[x.name] = graph.input(x.name, shape)
    # Keep layout-only values separate from native matrix references. An
    # unsupported consumer cannot silently drop a batch or reinterpret a table.
    tables, batched, axes = {}, {}, set()
    factors, queries, pointwise = {}, {}, {}
    layouts, grouped, normalized = {}, {}, {}
    for w in g.initializer:
        if w.data_type != onnx.TensorProto.BFLOAT16 or w.name in refs:
            raise ValueError(f"{w.name}: expected immutable BF16 initializer")
        data = onnx.numpy_helper.to_array(w)
        if len(w.dims) == 3 and w.dims[0] == 1 and tokens:
            import numpy as np
            # ONNX split-half RoPE stores only one copy of each angle.
            full = np.concatenate((data[0], data[0]), axis=1)
            tables[w.name] = graph.weight(w.name, list(full.shape), full.tobytes())
        else:
            refs[w.name] = graph.weight(w.name, list(w.dims), data.tobytes())
    ops = {"MatMul": "matmul", "Add": "add", "Mul": "mul",
           "Relu": "relu", "Transpose": "transpose", "Softmax": "softmax"}
    for node in g.node:
        name, = node.output
        if node.domain:
            raise ValueError(f"{name}: expected a standard ONNX operator")
        kind = node.op_type
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        args = list(node.input)
        if kind == "Constant" and list(attrs) == ["value"]:
            value = attrs["value"]
            if not value.dims and value.data_type == onnx.TensorProto.BFLOAT16:
                factors[name] = float(onnx.numpy_helper.to_array(value).item())
                continue
            if not value.dims and value.data_type == onnx.TensorProto.FLOAT and onnx.numpy_helper.to_array(value).item() == 1:
                pointwise[name] = ("one", None)
                continue
            if value.data_type == onnx.TensorProto.INT64 and list(value.dims) == [2]:
                layouts[name] = onnx.numpy_helper.to_array(value).tolist()
                continue
            if (value.data_type != onnx.TensorProto.INT64 or list(value.dims) != [1] or
                    onnx.numpy_helper.to_array(value).item() != 0):
                raise ValueError(f"{name}: expected batch axis zero")
            axes.add(name)
            continue
        if kind == "Reshape" and not attrs and len(args) == 2 and args[1] in layouts:
            layout = layouts[args[1]]
            if args[0] in refs and layout[0] == -1 and layout[1] > 0:
                grouped[name] = (refs[args[0]], layout[1])
            elif args[0] in normalized and layout == graph.shapes[normalized[args[0]]]:
                refs[name] = normalized[args[0]]
            else:
                raise ValueError(f"{name}: expected contiguous groups and original token layout")
            continue
        if kind == "Unsqueeze" and not attrs and args[1] in axes and args[0] in refs:
            batched[name] = refs[args[0]]
            continue
        if kind == "Squeeze" and len(args) == 2 and not attrs and args[1] in axes and args[0] in batched:
            refs[name] = batched[args[0]]
            continue
        if kind == "RotaryEmbedding":
            if (len(args) != 3 or args[0] not in batched or any(i not in tables for i in args[1:])
                    or set(attrs) != {"num_heads"}):
                raise ValueError(f"{name}: expected full split-half rotary embedding")
            data = batched[args[0]]
            cos, sin = (tables[i] for i in args[1:])
            if attrs["num_heads"]*graph.shapes[cos][1] != graph.shapes[data][1]:
                raise ValueError(f"{name}: inconsistent rotary heads")
            batched[name] = graph.emit(name, "rotary", [data, cos, sin])
            continue
        if kind == "Mul" and not attrs and args[0] in batched and args[1] in factors:
            queries[name] = (batched[args[0]], factors[args[1]])
            continue
        if kind == "Attention":
            if (len(args) != 3 or any(i not in batched for i in args[1:])
                    or (args[0] not in queries and args[0] not in batched)
                    or attrs.pop("scale", None) != (1.0 if args[0] in queries else None)
                    or set(attrs) != {"q_num_heads", "kv_num_heads", "is_causal", "softmax_precision"}
                    or attrs["is_causal"] != 1 or attrs["softmax_precision"] != onnx.TensorProto.FLOAT):
                raise ValueError(f"{name}: expected unmasked causal self-attention with FP32 softmax")
            k, v = (batched[i] for i in args[1:])
            q, scale = queries.get(args[0], (batched.get(args[0]), None))
            heads, kv = attrs["q_num_heads"], attrs["kv_num_heads"]
            if heads <= 0 or kv <= 0 or graph.shapes[q][1] % heads:
                raise ValueError(f"{name}: invalid head count")
            width = graph.shapes[q][1]//heads
            if scale is not None and (width <= 0 or scale != width**-0.5):
                raise ValueError(f"{name}: inconsistent query scale")
            if graph.shapes[k][1] != width*kv:
                raise ValueError(f"{name}: inconsistent KV heads")
            batched[name] = graph.emit(name, "causal_gqa", [q, k, v], width=width)
            continue
        # Collapse only a complete FP32 SiLU expression with one final
        # BF16 rounding. A sigmoid stored in BF16 has different semantics.
        if kind == "Cast" and attrs == {"to": onnx.TensorProto.FLOAT} and args[0] in refs:
            pointwise[name] = ("x", refs[args[0]])
            continue
        if any(i in pointwise for i in args):
            match kind, [pointwise.get(i) for i in args]:
                case "Neg", [("x", src)] if not attrs:
                    pointwise[name] = ("neg", src)
                case "Exp", [("neg", src)] if not attrs:
                    pointwise[name] = ("exp", src)
                case "Add", [("exp", src), ("one", None)] if not attrs:
                    pointwise[name] = ("denominator", src)
                case "Div", [("x", src), ("denominator", other)] if not attrs and src == other:
                    pointwise[name] = ("silu", src)
                case "Cast", [("silu", src)] if attrs == {"to": onnx.TensorProto.BFLOAT16}:
                    refs[name] = graph.emit(name, "silu", [src])
                case _:
                    raise ValueError(f"{name}: unsupported FP32 expression")
            continue
        if kind == "RMSNormalization":
            if (len(args) != 2 or attrs.pop("axis", -1) != -1 or attrs.pop("stash_type", 1) != 1
                    or set(attrs) - {"epsilon"} or args[1] not in refs):
                raise ValueError(f"{name}: expected last-axis RMS with FP32 accumulation")
            eps = attrs.get("epsilon", 1e-5)
            if args[0] in grouped:
                data, width = grouped[args[0]]
                if refs[args[1]] not in graph.vectors:
                    raise ValueError(f"{name}: expected a group RMS scale vector")
                normalized[name] = graph.emit(name, "rms", [data, refs[args[1]]], eps=eps, width=width)
            elif args[0] in refs:
                refs[name] = graph.emit(name, "rms", [refs[i] for i in args], eps=eps)
            else:
                raise ValueError(f"{name}: unexpected RMS layout")
            continue
        if any(i not in refs for i in args) and kind != "Gather":
            raise ValueError(f"{name}: unsupported {kind} operand or layout")
        # Exporters often share identical immutable masks across layers.
        if kind == "Identity" and not attrs:
            arg, = node.input
            refs[name] = refs[arg]
            continue
        if kind == "Gather" and tokens:
            table, indices = node.input
            if indices != x.name or attrs.pop("axis", 0) != 0 or attrs:
                raise ValueError(f"{name}: expected token Gather on axis zero")
            refs[name] = graph.embedding(name, refs[table], shape[0])
            continue
        if kind == "Gemm":
            if (len(node.input) != 2 or attrs.pop("transB", 0) != 1 or attrs.pop("transA", 0) or
                    attrs.pop("alpha", 1) != 1 or attrs.pop("beta", 1) != 1 or attrs):
                raise ValueError(f"{name}: expected bias-free transposed Gemm")
            refs[name] = graph.emit(name, "linear", [refs[i] for i in node.input])
            continue
        if kind not in ops:
            raise ValueError(f"{name}: unsupported ONNX operation {node.domain}.{node.op_type}")
        op = ops[node.op_type]
        if op == "softmax" and attrs.pop("axis", -1) not in (-1, 1):
            raise ValueError(f"{name}: softmax requires last axis")
        if op == "transpose" and attrs.pop("perm", [1, 0]) != [1, 0]:
            raise ValueError(f"{name}: expected transposed matrix")
        if attrs:
            raise ValueError(f"{name}: unsupported attributes {attrs}")
        refs[name] = graph.emit(name, op, [refs[i] for i in node.input])
    if y.name not in refs or graph.shapes[refs[y.name]] != [d.dim_value for d in y.type.tensor_type.shape.dim]:
        raise ValueError("ONNX output shape mismatch")
    return graph.finish(refs[y.name])
