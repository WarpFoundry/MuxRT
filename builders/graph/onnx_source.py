"""Shared ONNX source validation for the installed and standalone builders."""
import hashlib
import math
import os
from pathlib import Path
import re


def _revision(path):
    info = path.stat() if isinstance(path, Path) else os.fstat(path.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _bf16_chunks(file, revision, tensor):
    # External ONNX and native BF16 use the same little-endian row-major bytes.
    fields = {}
    for entry in tensor.external_data:
        if entry.key in ("offset", "length"):
            if entry.key in fields or not re.fullmatch(r"[0-9]+", entry.value):
                raise ValueError(f"{tensor.name}: invalid external weight range")
            fields[entry.key] = int(entry.value)
    offset = fields.get("offset", 0)
    size = 2 * math.prod(tensor.dims)
    if fields.get("length", revision[2]-offset) != size or offset + size > revision[2]:
        raise ValueError(f"{tensor.name}: wrong external BF16 extent")
    with file.open("rb") as stream:
        if _revision(stream) != revision:
            raise ValueError("external weight changed after validation")
        stream.seek(offset)
        while size:
            data = stream.read(min(size, 4 << 20))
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

    def read(tensor, *, bf16_chunks=False):
        if bf16_chunks and tensor.data_type != onnx.TensorProto.BFLOAT16:
            raise ValueError("expected BF16 weight")
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            data = onnx.numpy_helper.to_array(tensor)
            return (memoryview(data.view("u1")).cast("B"),) if bf16_chunks else data
        name = next(e.value for e in tensor.external_data if e.key == "location")
        file = path.parent/name
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed after validation")
        if bf16_chunks:
            return _bf16_chunks(file, checked[name], tensor)
        # The converter may populate raw_data. Keep only the array alive.
        ref = onnx.TensorProto()
        ref.CopyFrom(tensor)
        data = onnx.numpy_helper.to_array(ref, base_dir=str(path.parent))
        if _revision(file) != checked[name]:
            raise ValueError("external weight changed while reading")
        return data

    return graph, read
