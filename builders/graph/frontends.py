"""Decode source dialects without importing the other framework."""
from .ir import Graph


def torch_graph(path):
    import torch

    program = torch.export.load(path)
    inputs = {i.arg.name: i for i in program.graph_signature.input_specs}
    if [i.kind.name for i in program.graph_signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    graph, refs = Graph(), {}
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
                if value.dtype != torch.bfloat16:
                    raise ValueError(f"{n.name}: expected BF16 input")
                refs[n] = graph.input(n.name, list(value.shape))
                continue
            if spec.kind.name not in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR"):
                raise ValueError(f"{n.name}: unsupported Torch input")
            value = (program.state_dict if spec.target in program.state_dict else program.constants)[spec.target]
            if value.dtype != torch.bfloat16:
                raise ValueError(f"{n.name}: expected BF16 weight")
            data = value.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
            refs[n] = graph.weight(spec.target, list(value.shape), data)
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
    for t in (x, y):
        if t.type.tensor_type.elem_type != onnx.TensorProto.BFLOAT16:
            raise ValueError(f"{t.name}: expected BF16")
    refs[x.name] = graph.input(x.name, [d.dim_value for d in x.type.tensor_type.shape.dim])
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
