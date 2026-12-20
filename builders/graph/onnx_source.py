"""Shared ONNX source validation for the installed and standalone builders."""
import hashlib
from pathlib import Path
import re


def load_graph(path, minimum=23):
    import onnx

    path = Path(path)
    model = onnx.load(path, load_external_data=False)
    versions = [v.version for v in model.opset_import if not v.domain]
    if minimum == 23 and len(model.opset_import) != 1:
        raise ValueError("expected only the standard ONNX domain")
    if len(versions) != 1 or not minimum <= versions[0] <= 23 or model.functions:
        raise ValueError(f"expected ONNX opset {minimum}..23")
    graph = model.graph
    if graph.sparse_initializer or any(n.domain for n in graph.node):
        raise ValueError("expected dense initializers and standard ONNX operations")
    inputs = {x.name for x in graph.input}
    checked = set()
    for tensor in graph.initializer:
        if tensor.name in inputs:
            raise ValueError("overridable initializer")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        locations = [e.value for e in tensor.external_data if e.key == "location"]
        if len(locations) != 1 or not locations[0]:
            raise ValueError("missing or duplicate external weight location")
        name = locations[0]
        file = path.parent/name
        if Path(name).is_absolute() or ".." in Path(name).parts or not file.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("external weight outside graph directory")
        if name not in checked:
            if not file.is_file():
                raise ValueError("missing external weight file")
            if re.fullmatch(r"[0-9a-f]{64}\.data", name):
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file.stem:
                        raise ValueError("external weight digest mismatch")
            checked.add(name)
    # Checking the serialized in-memory model after loading all external bytes
    # would reconstruct a single protobuf and defeat external storage.
    onnx.checker.check_model(str(path) if checked else model)
    return graph


def initializer(tensor, path):
    import onnx

    if tensor.data_location != onnx.TensorProto.EXTERNAL:
        return onnx.numpy_helper.to_array(tensor)
    # The ONNX converter may populate raw_data. Keep only the array alive.
    ref = onnx.TensorProto()
    ref.CopyFrom(tensor)
    return onnx.numpy_helper.to_array(ref, base_dir=str(Path(path).parent))
