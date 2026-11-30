"""Synchronous Level Zero graph calls available inside a model's isolated worker."""

import ctypes as C
import json
from array import array
from contextlib import ExitStack
from math import prod
from sys import byteorder
from threading import Lock
from weakref import finalize

from .host_buffer import read_address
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

    def _bindings(self, inputs, outputs):
        input_names = {
            k for k, port in self.ports.items() if port["direction"] == "input"
        }
        if inputs.keys() != input_names:
            raise ValueError(f"expected graph inputs {sorted(input_names)}")
        if not outputs.keys() <= self.ports.keys() - input_names:
            raise ValueError("unknown graph output")
        destinations = []
        for key, port in self.ports.items():
            count = prod(port["shape"])
            code = port_format(port)
            width = port_width(port)
            view = None
            if key in inputs or key in outputs:
                view = memoryview(inputs[key] if key in inputs else outputs[key])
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
                    raise ValueError(
                        f"input shape mismatch: {key}"
                        if key in inputs
                        else f"output shape mismatch: {key}"
                    )
                if key in outputs and view.readonly:
                    raise ValueError(f"output {key} requires a writable buffer")
                if key in outputs and len(outputs) > 1:
                    address = C.addressof(C.c_ubyte.from_buffer(view))
                    end = address + view.nbytes
                    if any(
                        address < stop and start < end for start, stop in destinations
                    ):
                        raise ValueError("graph output buffers overlap")
                    destinations.append((address, end))
            yield key, code, count, count * width, view

    def staging_bytes(self, inputs, *, outputs=None):
        """Additional Python-side tensor data for newly allocated outputs."""
        return sum(
            size
            for _, _, _, size, view in self._bindings(inputs, outputs or {})
            if view is None
        )

    def __call__(self, inputs, *, outputs=None):
        """Run synchronously. Supplied output buffers retain their identity in the result."""
        supplied = {} if outputs is None else outputs
        results = dict(supplied)
        buffers = []
        owners = []
        with ExitStack() as exports:
            for key, code, count, size, view in self._bindings(inputs, supplied):
                raw = C.c_ubyte * size
                if view is None:
                    results[key] = array(code, [0]) * count
                    view = memoryview(results[key])
                if view.readonly:
                    address = exports.enter_context(read_address(view))
                else:
                    owner = raw.from_buffer(view)
                    address = C.addressof(owner)
                    owners.append(owner)
                buffers.append(Buffer(key.encode(), address, size))
            with self.lock:
                checked(
                    self.library.edge_graph_run(
                        self.handle, (Buffer * len(buffers))(*buffers), len(buffers)
                    )
                )
        return results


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
