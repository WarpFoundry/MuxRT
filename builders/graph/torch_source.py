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


def nodes(path, namespace, schemas):
    """Yield FX nodes and their immutable bindings, retaining schemas until lowering ends."""
    import torch

    library = torch.library.Library(namespace, "FRAGMENT")
    for schema in schemas:
        if not hasattr(getattr(torch.ops, namespace), schema.split("(")[0]):
            library.define(schema)
    program = torch.export.load(path)
    signature = program.graph_signature
    if [spec.kind.name for spec in signature.output_specs] != ["USER_OUTPUT"]:
        raise ValueError("expected one immutable output")
    inputs = {spec.arg.name: spec for spec in signature.input_specs}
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
