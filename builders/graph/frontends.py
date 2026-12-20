"""Decode source dialects without importing the other framework."""
from .ir import Graph


def torch_graph(path):
    import torch

    # Deserialization needs schemas, not executable Python implementations.
    library = torch.library.Library("muxrt", "FRAGMENT")
    for schema in ("rms(Tensor x, Tensor weight, float eps) -> Tensor",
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
    if len(versions) != 1 or not 13 <= versions[0] <= 23:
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
    for w in g.initializer:
        if w.data_type != onnx.TensorProto.BFLOAT16 or w.name in refs:
            raise ValueError(f"{w.name}: expected immutable BF16 initializer")
        refs[w.name] = graph.weight(w.name, list(w.dims), onnx.numpy_helper.to_array(w).tobytes())
    ops = {"MatMul": "matmul", "Add": "add", "Mul": "mul",
           "Relu": "relu", "Transpose": "transpose", "Softmax": "softmax"}
    for node in g.node:
        name, = node.output
        # Exporters often share identical immutable masks across layers.
        if not node.domain and node.op_type == "Identity" and not node.attribute:
            arg, = node.input
            refs[name] = refs[arg]
            continue
        if not node.domain and node.op_type == "Gather" and tokens:
            table, indices = node.input
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if indices != x.name or attrs.pop("axis", 0) != 0 or attrs:
                raise ValueError(f"{name}: expected token Gather on axis zero")
            refs[name] = graph.embedding(name, refs[table], shape[0])
            continue
        if node.domain == "muxrt.graph":
            if [v.version for v in model.opset_import if v.domain == node.domain] != [1]:
                raise ValueError("expected muxrt.graph operator set 1")
            schema = {"SiLU": ("silu", 1, set()), "RMS": ("rms", 2, {"eps"}),
                      "Rotary": ("rotary", 3, set()), "CausalGQA": ("causal_gqa", 3, {"width"})}
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type not in schema or schema[node.op_type][1:] != (len(node.input), set(attrs)):
                raise ValueError(f"{name}: invalid muxrt.graph operator")
            refs[name] = graph.emit(name, schema[node.op_type][0], [refs[i] for i in node.input], **attrs)
            continue
        if not node.domain and node.op_type == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if (len(node.input) != 2 or attrs.pop("transB", 0) != 1 or attrs.pop("transA", 0) or
                    attrs.pop("alpha", 1) != 1 or attrs.pop("beta", 1) != 1 or attrs):
                raise ValueError(f"{name}: expected bias-free transposed Gemm")
            refs[name] = graph.emit(name, "linear", [refs[i] for i in node.input])
            continue
        if node.domain or node.op_type not in ops:
            raise ValueError(f"{name}: unsupported ONNX operation {node.domain}.{node.op_type}")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        op = ops[node.op_type]
        if op == "softmax" and attrs.pop("axis", -1) not in (-1, 1):
            raise ValueError(f"{name}: softmax requires last axis")
        if op == "transpose" and attrs.pop("perm", [1, 0]) != [1, 0]:
            raise ValueError(f"{name}: expected transposed matrix")
        if attrs:
            raise ValueError(f"{name}: unsupported attributes {attrs}")
        refs[name] = graph.emit(name, op, [refs[i] for i in node.input])
    if graph.shapes[refs[y.name]] != [d.dim_value for d in y.type.tensor_type.shape.dim]:
        raise ValueError("ONNX output shape mismatch")
    return graph.finish(refs[y.name])
