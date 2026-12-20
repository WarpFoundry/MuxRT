"""Read a trusted torch.export graph without installing Python operator kernels."""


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
