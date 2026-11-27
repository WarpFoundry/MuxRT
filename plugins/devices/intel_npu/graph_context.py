"""Synchronous Level Zero graph calls available inside a model's isolated worker."""

from array import array
import ctypes as C
import json
from math import prod
from pathlib import Path
from threading import Lock
from weakref import finalize


class Buffer(C.Structure):
    _fields_ = [("name", C.c_char_p), ("data", C.c_void_p), ("bytes", C.c_size_t)]


def checked(error):
    if error:
        raise RuntimeError(error.decode())


class Graph:
    def __init__(self, library, bdf, options):
        self.library = library
        self.ports = options["ports"]
        self.handle = C.c_void_p()
        self.lock = Lock()
        checked(
            library.edge_graph_open(
                bdf.encode(), json.dumps(options).encode(), C.byref(self.handle)
            )
        )
        finalize(self, library.edge_graph_close, self.handle)

    def __call__(self, inputs):
        """Submit native FP32 input buffers; returned flat arrays belong to this call."""
        names = {
            key for key, port in self.ports.items() if port["direction"] == "input"
        }
        if inputs.keys() != names:
            raise ValueError(f"expected graph inputs {sorted(names)}")
        buffers = []
        owners = []
        outputs = {}
        for key, port in self.ports.items():
            count = prod(port["shape"])
            if key in inputs:
                view = memoryview(inputs[key])
                if (
                    view.format != "f"
                    or not view.c_contiguous
                    or view.nbytes != count * 4
                ):
                    raise ValueError(
                        f"{key} requires {count} contiguous native FP32 elements"
                    )
                if view.ndim != 1 and list(view.shape) != port["shape"]:
                    raise ValueError(f"input shape mismatch: {key}")
                ctor = C.c_float * count
                owner = (
                    ctor.from_buffer_copy(view)
                    if view.readonly
                    else ctor.from_buffer(view)
                )
            else:
                outputs[key] = array("f", [0]) * count
                owner = (C.c_float * count).from_buffer(outputs[key])
            owners.append(owner)
            buffers.append(Buffer(key.encode(), C.addressof(owner), count * 4))
        with self.lock:
            checked(
                self.library.edge_graph_run(
                    self.handle, (Buffer * len(buffers))(*buffers), len(buffers)
                )
            )
        return outputs


def load_context(plan):
    options = plan["options"]
    graphs = options["graphs"]
    blob_bytes = sum(Path(spec["blob"]).stat().st_size for spec in graphs.values())
    port_bytes = sum(
        prod(port["shape"]) * 4
        for spec in graphs.values()
        for port in spec["ports"].values()
    )
    budget = plan["resident_mib"].get("cpu:0", 0) << 20
    if blob_bytes + port_bytes > budget:
        raise ValueError(
            f"NPU graphs need at least {blob_bytes + port_bytes} resident host bytes, budget {budget}"
        )
    library = C.CDLL(options["library"])
    library.edge_graph_open.argtypes = [C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)]
    library.edge_graph_open.restype = C.c_char_p
    library.edge_graph_run.argtypes = [C.c_void_p, C.POINTER(Buffer), C.c_size_t]
    library.edge_graph_run.restype = C.c_char_p
    library.edge_graph_close.argtypes = [C.c_void_p]
    library.edge_graph_close.restype = None
    (device,) = plan["compute"]
    kind, bdf = device.split(":", 1)
    if kind != "npu":
        raise ValueError("expected an Intel NPU plan")
    return {
        "storage": {"blob_bytes": blob_bytes, "port_bytes": port_bytes},
        "graphs": {key: Graph(library, bdf, graph) for key, graph in graphs.items()},
    }
