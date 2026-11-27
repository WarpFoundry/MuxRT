"""Synchronous Level Zero graph calls available inside a model's isolated worker."""

from array import array
import ctypes as C
import json
from math import prod
from sys import byteorder
from threading import Lock
from weakref import finalize

from .port_types import port_format, port_width, resident_storage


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
        """Submit contiguous buffers in the compiled port types; returned flat arrays belong to this call."""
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
            code = port_format(port)
            width = port_width(port)
            raw = C.c_ubyte * (count * width)
            if key in inputs:
                view = memoryview(inputs[key])
                if (
                    view.format
                    not in {
                        code,
                        "@" + code,
                        "=" + code,
                        ("<" if byteorder == "little" else ">") + code,
                    }
                    or not view.c_contiguous
                    or view.itemsize != width
                    or view.nbytes != count * width
                ):
                    raise ValueError(
                        f"{key} requires {count} contiguous native {port['dtype']} elements"
                    )
                if view.ndim != 1 and list(view.shape) != port["shape"]:
                    raise ValueError(f"input shape mismatch: {key}")
                owner = (
                    raw.from_buffer_copy(view)
                    if view.readonly
                    else raw.from_buffer(view)
                )
            else:
                outputs[key] = array(code, [0]) * count
                owner = raw.from_buffer(outputs[key])
            owners.append(owner)
            buffers.append(Buffer(key.encode(), C.addressof(owner), count * width))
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
    storage = resident_storage(
        ((spec["blob"], spec["ports"]) for spec in graphs.values()),
        plan["resident_mib"].get("cpu:0", 0),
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
        "storage": storage,
        "graphs": {key: Graph(library, bdf, graph) for key, graph in graphs.items()},
    }
