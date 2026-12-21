"""Shared ONNX source validation for the installed and standalone builders."""
import hashlib
import json
import math
import os
from pathlib import Path
import re


def _revision(path):
    info = path.stat() if isinstance(path, Path) else os.fstat(path.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _extent(revision, tensor, encoding):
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
    return offset, size


def _chunks(file, revision, tensor, limit, offset, size):
    # Read checked row-major bytes without populating protobuf raw_data.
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


def _row_contract(model, requested):
    # A symbolic ONNX dim_param alone does not encode numeric bounds.
    entries = [entry.value for entry in model.metadata_props if entry.key == "muxrt.graph.row_range"]
    if not entries:
        return
    if len(entries) != 1 or requested is None:
        raise ValueError("expected one ONNX row contract and explicit --row-range")
    bounds = json.loads(entries[0])
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds)
            or not 1 <= bounds[0] <= requested[0] < requested[1] <= bounds[1] <= 262144):
        raise ValueError("requested row range exceeds ONNX export constraints or invalid bounds")


def load_graph(path, minimum=23, *, row_range=None, bindings=None):
    """Return the graph and a reader bound to its validated external files."""
    import onnx

    path = Path(path)
    revision = _revision(path)
    model = onnx.load(path, load_external_data=False)
    _row_contract(model, row_range)
    versions = [v.version for v in model.opset_import if not v.domain]
    if minimum == 23 and len(model.opset_import) != 1:
        raise ValueError("expected only the standard ONNX domain")
    if len(versions) != 1 or not minimum <= versions[0] <= 23 or model.functions:
        raise ValueError(f"expected ONNX opset {minimum}..23")
    graph = model.graph
    if bindings is not None:
        bindings.check_onnx(model)
    if graph.sparse_initializer or (bindings is None and any(n.domain for n in graph.node)):
        raise ValueError("expected dense initializers and standard ONNX operations")
    inputs = {x.name for x in graph.input}
    encodings = {onnx.TensorProto.BFLOAT16: ("BF16", 2), onnx.TensorProto.FLOAT16: ("FP16", 2),
                 onnx.TensorProto.FLOAT: ("FP32", 4)}

    extents = {}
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
        if tensor.data_type in encodings:
            extents[tensor.name] = _extent(checked[name], tensor, encodings[tensor.data_type])
    # Check by path so large inline models need no second Python serialization.
    onnx.checker.check_model(str(path))
    if _revision(path) != revision:
        raise ValueError("ONNX graph changed during validation")

    def read(tensor, *, chunk_bytes):
        if tensor.data_type not in encodings or chunk_bytes <= 0:
            raise ValueError("invalid ONNX weight encoding or chunk size")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            data = onnx.numpy_helper.to_array(tensor)
            view = memoryview(data.view("u1")).cast("B")
            return (view[i:i+chunk_bytes] for i in range(0, len(view), chunk_bytes))
        name = next(e.value for e in tensor.external_data if e.key == "location")
        file = path.parent/name
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed after validation")
        return _chunks(file, checked[name], tensor, chunk_bytes, *extents[tensor.name])

    return graph, read
