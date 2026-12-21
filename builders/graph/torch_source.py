"""Read a trusted torch.export graph without installing Python operator kernels."""


def weight_chunks(tensor, limit=4 << 20):
    """Slice on the source device before copying or changing the layout."""
    import torch

    tensor = tensor.detach()
    row_bytes = tensor.nbytes // tensor.shape[0]
    if limit < row_bytes:
        raise ValueError("weight chunk must fit one row")
    rows = limit // row_bytes
    column_major = tensor.ndim == 2 and tensor.device.type == "cpu" and tensor.T.is_contiguous()
    for start in range(0, tensor.shape[0], rows):
        block = tensor[start:start+rows]
        # Pack the adjacent columns first so the CPU transpose sees a
        # dense matrix instead of one strided load per output element.
        if column_major:
            block = block.T.contiguous().T
        flat = block.cpu().contiguous().reshape(-1)
        del block
        # A singleton may still have a non-unit stride after contiguous().
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        yield memoryview(flat.view(torch.uint8).numpy()).cast("B")
        del flat


def nodes(path, *, row_range=None):
    """Read standard Torch exports without installing process-wide operator schemas."""
    import torch

    try:
        program = torch.export.load(path)
    except RuntimeError as exc:
        raise ValueError(f"cannot load Torch export: {exc} For legacy custom operators, "
                         "migrate to standard ATen operations before import") from exc
    signature = program.graph_signature
    if [spec.kind.name for spec in signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    inputs = {spec.arg.name: spec for spec in signature.input_specs}
    if row_range is not None:
        # Do not specialize an expression (for example 2*s) as a free row count.
        data, = [node for node in program.graph.nodes if node.op == "placeholder"
                 and inputs[node.name].kind.name == "USER_INPUT"]
        output, = [node for node in program.graph.nodes if node.op == "output"]
        result, = torch.utils._pytree.tree_leaves(output.args)
        x, y = data.meta["val"], result.meta["val"]
        if (x.ndim != 2 or y.ndim != 2 or not isinstance(x.shape[0], torch.SymInt)
                or not isinstance(y.shape[0], torch.SymInt)
                or type(x.shape[1]) is not int or type(y.shape[1]) is not int
                or x.shape[0].node.expr != y.shape[0].node.expr):
            raise ValueError("expected one shared symbolic row dimension")
        symbol = x.shape[0].node.expr
        bounds = program.range_constraints.get(symbol)
        if (not symbol.is_Symbol or bounds is None or row_range[0] < bounds.lower
                or row_range[1] > bounds.upper):
            raise ValueError("requested row range exceeds Torch export constraints")
    for node in program.graph.nodes:
        if node.op != "placeholder":
            yield node, None, None
            continue
        spec = inputs[node.name]
        if spec.kind.name == "USER_INPUT":
            value = node.meta.get("val")
            target = None
        elif spec.kind.name in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR"):
            target = spec.target
            lifted = spec.kind.name == "CONSTANT_TENSOR" or (
                spec.kind.name == "BUFFER" and spec.persistent is False)
            value = (program.constants if lifted else program.state_dict).get(target)
        else:
            raise ValueError(f"{node.name}: unsupported Torch input")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{node.name}: expected a tensor binding")
        yield node, target, value
