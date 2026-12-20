"""Shared ONNX source validation for the installed and standalone builders."""
import hashlib
import math
import os
from pathlib import Path
import re


def _revision(path):
    info = path.stat() if isinstance(path, Path) else os.fstat(path.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _chunks(file, revision, tensor, encoding, limit):
    # Read checked row-major bytes without populating protobuf raw_data.
    fields = {}
    for entry in tensor.external_data:
        if entry.key in ("offset", "length"):
            if entry.key in fields or not re.fullmatch(r"[0-9]+", entry.value):
                raise ValueError(f"{tensor.name}: invalid external weight range")
            fields[entry.key] = int(entry.value)
    offset = fields.get("offset", 0)
    label, width = encoding
    size = width * math.prod(tensor.dims)
    if fields.get("length", revision[2]-offset) != size or offset + size > revision[2]:
        raise ValueError(f"{tensor.name}: wrong external {label} extent")
    with file.open("rb") as stream:
        if _revision(stream) != revision:
            raise ValueError("external weight changed after validation")
        stream.seek(offset)
        while size:
            data = stream.read(min(size, limit))
            if not data:
                raise ValueError(f"{tensor.name}: truncated external weight")
            yield data
            size -= len(data)
            del data
        if _revision(stream) != revision or _revision(file) != revision:
            raise ValueError("external weight changed while reading")


def load_graph(path, minimum=23):
    """Return the graph and a reader bound to its validated external files."""
    import onnx

    path = Path(path)
    revision = _revision(path)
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
    checked = {}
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
            checked[name] = _revision(file)
            if re.fullmatch(r"[0-9a-f]{64}\.data", name):
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file.stem:
                        raise ValueError("external weight digest mismatch")
    # Check by path so large inline models need no second Python serialization.
    onnx.checker.check_model(str(path))
    if _revision(path) != revision:
        raise ValueError("ONNX graph changed during validation")

    encodings = {onnx.TensorProto.BFLOAT16: ("BF16", 2), onnx.TensorProto.FLOAT16: ("FP16", 2),
                 onnx.TensorProto.FLOAT: ("FP32", 4)}

    def read(tensor, *, chunk_bytes=None):
        if chunk_bytes is not None and (tensor.data_type not in encodings or chunk_bytes <= 0):
            raise ValueError("invalid ONNX weight encoding or chunk size")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            data = onnx.numpy_helper.to_array(tensor)
            if chunk_bytes is None:
                return data
            view = memoryview(data.view("u1")).cast("B")
            return (view[i:i+chunk_bytes] for i in range(0, len(view), chunk_bytes))
        name = next(e.value for e in tensor.external_data if e.key == "location")
        file = path.parent/name
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed after validation")
        if chunk_bytes is not None:
            return _chunks(file, checked[name], tensor, encodings[tensor.data_type], chunk_bytes)
        # The converter may populate raw_data. Keep only the array alive.
        ref = onnx.TensorProto()
        ref.CopyFrom(tensor)
        data = onnx.numpy_helper.to_array(ref, base_dir=str(path.parent))
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed while reading")
        return data

    return graph, read
