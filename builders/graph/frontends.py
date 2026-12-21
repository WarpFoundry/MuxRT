"""Decode source dialects without importing the other framework."""
from .ir import OPERANDS, SourceGraph
from .torch_attention import CausalAttention, collect_heads, lower as lower_attention, lower_sdpa
from .torch_source import nodes as torch_nodes, weight_chunks
from .onnx_source import load_graph


def _torch_norm(start, pending):
    """Recognize the BF16 rounding boundary before the learned scale."""
    def only(node, target):
        if len(node.users) == 1:
            user, = node.users
            if str(user.target) == target and not user.kwargs:
                return user
        raise ValueError(f"{node.name}: expected one RMS consumer {target}")

    grouped = str(start.target) == "aten.reshape.default"
    norm = only(start, "aten.rms_norm.default") if grouped else start
    if start.kwargs or len(norm.args) != 4:
        raise ValueError(f"{start.name}: expected explicit unweighted RMSNorm")
    data, dims, scale, eps = norm.args
    if (scale is not None or type(eps) is not float or len(dims) != 1
            or type(dims[0]) is not int or dims[0] <= 0):
        raise ValueError(f"{norm.name}: expected unweighted RMSNorm over the last dimension")
    mul = only(norm, "aten.mul.Tensor")
    if len(mul.args) != 2 or mul.args[1] is not norm:
        raise ValueError(f"{norm.name}: expected scale times normalized rows")
    if grouped:
        end = only(mul, "aten.reshape_as.default")
        if (len(start.args) != 2 or start.args[1] != [-1, dims[0]] or data is not start
                or end.args != (mul, start.args[0])):
            raise ValueError(f"{start.name}: invalid grouped RMS reshape")
        pending[norm] = pending[mul] = None
        data = start.args[0]
    else:
        end = mul
    pending[end] = data, mul.args[0], dims[0], eps, grouped


def _bounds(row_range):
    if row_range is not None and (len(row_range) != 2 or any(type(n) is not int for n in row_range)
                                  or not 1 <= row_range[0] < row_range[1] <= 262144):
        raise ValueError("expected 1 <= MIN < MAX <= 262144")


def torch_graph(path, *, row_range=None, bindings=None):
    import torch

    _bounds(row_range)
    graph, refs = SourceGraph(), {}
    pending = {}
    heads = {}
    tokens = None
    weights = {}
    ops = {"aten.linear.default": "linear", "aten.silu.default": "silu",
           "aten.mm.default": "matmul", "aten.matmul.default": "matmul",
           "aten.add.Tensor": "add", "aten.mul.Tensor": "mul",
           "aten.relu.default": "relu", "aten.softmax.int": "softmax",
           "aten.transpose.int": "transpose", "aten.t.default": "transpose"}
    if bindings is not None:
        bindings.declare_torch(torch)
    for n, target, value in torch_nodes(path, row_range=row_range):
        if n.op == "output":
            result, = torch.utils._pytree.tree_leaves(n.args)
            return graph.finish(refs[result], row_range=row_range)
        if n.op == "placeholder":
            if target is None:
                if value.dtype in (torch.int32, torch.int64) and value.ndim == 1:
                    if tokens is not None or graph.nodes:
                        raise ValueError("expected one token vector")
                    tokens = n
                    continue
                if tokens is not None:
                    raise ValueError("expected one token vector")
                if value.dtype != torch.bfloat16:
                    raise ValueError(f"{n.name}: expected BF16 input")
                refs[n] = graph.input(n.name, [row_range[1], value.shape[1]] if row_range else list(value.shape))
                continue
            if value.dtype != torch.bfloat16:
                raise ValueError(f"{n.name}: expected BF16 weight")
            alias = (value.device, value.data_ptr(), tuple(value.shape), value.stride())
            if alias not in weights:
                weights[alias] = graph.bind_chunks(target, list(value.shape),
                                                   lambda tensor=value: weight_chunks(tensor))
            refs[n] = weights[alias]
        elif bindings is not None and n.op == "call_function" and str(n.target) in bindings.rules:
            if n.kwargs:
                raise ValueError("expected positional native inputs")
            values = [getattr(arg, "meta", {}).get("val") for arg in (*n.args, n)]
            if any(not isinstance(v, torch.Tensor) or v.dtype != torch.bfloat16 or v.ndim != 2
                   for v in values):
                raise ValueError("native Torch calls require BF16 matrices")
            def dimensions(v):
                return tuple(d.node.expr if isinstance(d, torch.SymInt) else d for d in v.shape)
            if any(dimensions(v) != dimensions(values[0]) for v in values[1:]):
                raise ValueError("native Torch shape mismatch")
            refs[n] = bindings.emit(graph, n.name, str(n.target), n.args, refs)
        elif n in pending:
            binding = pending.pop(n)
            if binding is None:
                continue
            if isinstance(binding, CausalAttention):
                refs[n] = graph.emit(n.name, "causal_gqa", binding.args, width=binding.width)
                continue
            data, scale, width, eps, grouped = binding
            x, w = refs.get(data), refs.get(scale)
            if (x is None or w not in graph.vectors or graph.shapes[w] != [1, width]
                    or (not grouped and graph.shapes[x][1] != width)):
                raise ValueError(f"{n.name}: invalid RMS scale or width")
            attrs = {"width": width} if grouped else {}
            refs[n] = graph.emit(n.name, "rms", [x, w], eps=eps, **attrs)
        elif n.op == "call_function" and str(n.target) == "aten.view.default":
            if not collect_heads(n, graph, refs, pending, heads):
                lower_attention(n, graph, refs, pending)
        elif n.op == "call_function" and n.target == torch.ops.aten.scaled_dot_product_attention.default:
            lower_sdpa(n, graph, refs, pending, heads)
        elif n.op == "call_function" and str(n.target) in ("aten.rms_norm.default", "aten.reshape.default"):
            _torch_norm(n, pending)
        elif n.op == "call_function" and str(n.target) == "aten.embedding.default":
            if (tokens is None or n.args[1] is not tokens or n.kwargs or
                    (len(n.args) > 2 and type(n.args[2]) is not int) or
                    tuple(n.args[3:]) not in ((), (False,), (False, False))):
                raise ValueError(f"{n.name}: expected plain token embedding")
            refs[n] = graph.embedding(n.name, refs[n.args[0]], tokens.meta["val"].shape[0])
        elif n.op == "call_function" and str(n.target) in ops:
            op = ops[str(n.target)]
            count = OPERANDS[op]
            args, extra = n.args[:count], n.args[count:]
            if n.kwargs or len(args) != count or any(x not in refs for x in args):
                raise ValueError(f"{n.name}: expected matrix operands without keyword arguments")
            if op == "softmax":
                if extra not in ((1,), (-1,)):
                    raise ValueError(f"{n.name}: expected last-axis softmax")
            elif str(n.target) == "aten.transpose.int":
                if (len(extra) != 2 or any(type(d) is not int or not -2 <= d < 2 for d in extra)
                        or extra[0] % 2 == extra[1] % 2):
                    raise ValueError(f"{n.name}: expected transposed matrix")
            elif extra:
                raise ValueError(f"{n.name}: unsupported {op} attributes or bias")
            refs[n] = graph.emit(n.name, op, [refs[x] for x in args])
        else:
            raise ValueError(f"{n.name}: unsupported Torch operation {n.target}")
    raise ValueError("missing Torch output")


def _rotary_chunks(initializer, tensor, limit=4 << 20):
    """Expand each BF16 half-table row without decoding its numeric values."""
    import numpy as np

    row_bytes = 2*tensor.dims[2]
    rows = limit // (2*row_bytes)
    if not rows:
        raise ValueError("rotary chunk must fit one expanded row")
    for data in initializer(tensor, chunk_bytes=rows*row_bytes):
        half = np.frombuffer(data, dtype=np.uint8).reshape(-1, row_bytes)
        yield memoryview(np.tile(half, (1, 2))).cast("B")
        del half, data


def onnx_graph(path, *, row_range=None, bindings=None):
    import onnx

    _bounds(row_range)
    g, initializer = load_graph(path, minimum=13, row_range=row_range, bindings=bindings)
    graph, refs = SourceGraph(), {}
    x, = g.input
    y, = g.output
    tokens = x.type.tensor_type.elem_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
    shape = [d.dim_value for d in x.type.tensor_type.shape.dim]
    output_shape = [d.dim_value for d in y.type.tensor_type.shape.dim]
    if row_range:
        source, result = x.type.tensor_type.shape.dim, y.type.tensor_type.shape.dim
        if (tokens or len(source) != 2 or len(result) != 2 or not source[0].dim_param
                or source[0].dim_param != result[0].dim_param or not shape[1] or not output_shape[1]):
            raise ValueError("expected one shared symbolic row dimension")
        shape[0] = output_shape[0] = row_range[1]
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
        if len(w.dims) == 3 and w.dims[0] == 1 and tokens:
            # ONNX split-half RoPE stores only one copy of each angle.
            tables[w.name] = graph.bind_chunks(w.name, [w.dims[1], 2*w.dims[2]],
                                                lambda tensor=w: _rotary_chunks(initializer, tensor))
        else:
            refs[w.name] = graph.bind_chunks(w.name, list(w.dims),
                                             lambda tensor=w: initializer(tensor, chunk_bytes=4 << 20))
    ops = {"MatMul": "matmul", "Add": "add", "Mul": "mul",
           "Relu": "relu", "Transpose": "transpose", "Softmax": "softmax"}
    for node in g.node:
        name, = node.output
        if node.domain:
            if bindings is None or node.attribute or getattr(node, "overload", ""):
                raise ValueError("unsupported native ONNX call")
            refs[name] = bindings.emit(graph, name, (node.domain, node.op_type), node.input, refs)
            continue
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
            # Torch's mm exporter writes beta=0 for absent C. Neither
            # spelling permits dropping a third operand, even with beta=0.
            transposed = attrs.pop("transB", 0)
            if (len(args) != 2 or transposed not in (0, 1) or attrs.pop("transA", 0) or
                    attrs.pop("alpha", 1) != 1 or attrs.pop("beta", 1) not in (0, 1) or attrs):
                raise ValueError(f"{name}: expected unscaled bias-free Gemm")
            refs[name] = graph.emit(name, "linear" if transposed else "matmul", [refs[i] for i in args])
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
    if y.name not in refs or graph.shapes[refs[y.name]] != output_shape:
        raise ValueError("ONNX output shape mismatch")
    return graph.finish(refs[y.name], row_range=row_range)
