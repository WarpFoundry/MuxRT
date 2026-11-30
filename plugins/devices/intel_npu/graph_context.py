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


class _BorrowedOutput:
    """One completed graph output in the producer's resident port."""

    def __init__(self, graph, spec, port):
        self._graph = graph
        self._generation = graph.generation
        self._address = port.data
        self._size = port.bytes
        self._format = port_format(spec)
        self._shape = tuple(spec["shape"])

    def _current_address(self):
        if self._graph.generation != self._generation:
            raise ValueError("borrowed NPU output expired on a later submission")
        return self._address

    def copy(self):
        """Create an independent flat array while this port still holds the result."""
        with self._graph.lock:
            address = self._current_address()
            unit = array(self._format, [0])
            result = unit * (self._size // unit.itemsize)
            destination, count = result.buffer_info()
            C.memmove(destination, address, count * result.itemsize)
            return result


class Graph:
    def __init__(self, library, bdf, options):
        self.library = library
        self.ports = options["ports"]
        self.handle = C.c_void_p()
        self.lock = Lock()
        self.generation = 0
        checked(
            library.muxrt_graph_open(
                bdf.encode(), json.dumps(options).encode(), C.byref(self.handle)
            )
        )
        finalize(self, library.muxrt_graph_close, self.handle)

    def _bindings(self, inputs, outputs, borrowed):
        input_names = {
            k for k, port in self.ports.items() if port["direction"] == "input"
        }
        if inputs.keys() != input_names:
            raise ValueError(f"expected graph inputs {sorted(input_names)}")
        if not (outputs.keys() | borrowed) <= self.ports.keys() - input_names:
            raise ValueError("unknown graph output")
        if borrowed & outputs.keys():
            raise ValueError("output has both a destination and a borrow request")
        destinations = []
        for key, port in self.ports.items():
            count = prod(port["shape"])
            code = port_format(port)
            width = port_width(port)
            view = None
            if key in inputs or key in outputs:
                value = inputs[key] if key in inputs else outputs[key]
                if key in inputs and isinstance(value, _BorrowedOutput):
                    if (
                        value._format != code
                        or value._shape != tuple(port["shape"])
                        or value._size != count * width
                    ):
                        raise ValueError(
                            f"borrowed port layout does not match input {key}"
                        )
                    yield key, code, count, count * width, value
                    continue
                view = memoryview(value)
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

    def copy_bytes(self):
        """Cumulative host memcpy bytes at the native graph's input and output ports."""
        read = C.c_uint64()
        written = C.c_uint64()
        with self.lock:
            self.library.muxrt_graph_copy_bytes(
                self.handle, C.byref(read), C.byref(written)
            )
        return {"input": read.value, "output": written.value}

    def staging_bytes(self, inputs, *, outputs=None, borrow_outputs=()):
        """Additional Python-side tensor data for newly allocated outputs."""
        borrowed = frozenset(borrow_outputs)
        return sum(
            size
            for key, _, _, size, view in self._bindings(inputs, outputs or {}, borrowed)
            if view is None and key not in borrowed
        )

    def __call__(self, inputs, *, outputs=None, borrow_outputs=()):
        """Borrowed ports are valid until the producer's next native submission."""
        supplied = {} if outputs is None else outputs
        borrowed = frozenset(borrow_outputs)
        results = dict(supplied)
        buffers = []
        owners = []
        graphs = {self}
        graphs.update(
            value._graph
            for value in inputs.values()
            if isinstance(value, _BorrowedOutput)
        )
        with ExitStack() as stack:
            # Two threads may forward ports in opposite directions.
            for graph in sorted(graphs, key=id):
                stack.enter_context(graph.lock)
            for key, code, count, size, view in self._bindings(
                inputs, supplied, borrowed
            ):
                if key in borrowed:
                    address = None
                elif isinstance(view, _BorrowedOutput):
                    address = view._current_address()
                else:
                    if view is None:
                        results[key] = array(code, [0]) * count
                        view = memoryview(results[key])
                    if view.readonly:
                        address = stack.enter_context(read_address(view))
                    else:
                        owner = (C.c_ubyte * size).from_buffer(view)
                        address = C.addressof(owner)
                        owners.append(owner)
                buffers.append(Buffer(key.encode(), address, size))
            ports = (Buffer * len(buffers))(*buffers)
            self.generation += 1
            checked(self.library.muxrt_graph_run(self.handle, ports, len(ports)))
            for key, port in zip(self.ports, ports):
                if key in borrowed:
                    results[key] = _BorrowedOutput(self, self.ports[key], port)
        return results


def load_context(plan):
    options = plan["options"]
    graphs = options["graphs"]
    storage = resident_storage(
        ((spec["blob"], spec["ports"]) for spec in graphs.values()),
        plan["resident_mib"].get("cpu:0", 0),
    )
    library = C.CDLL(options["library"])
    # Bind the ABI of older externally supplied graph libraries to the current names.
    for operation in ("open", "run", "close", "copy_bytes", "fixed_ready"):
        symbol = "muxrt_graph_" + operation
        if not hasattr(library, symbol):
            legacy = getattr(library, "edge_graph_" + operation, None)
            if legacy is not None:
                setattr(library, symbol, legacy)
    library.muxrt_graph_open.argtypes = [C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)]
    library.muxrt_graph_open.restype = C.c_char_p
    library.muxrt_graph_run.argtypes = [C.c_void_p, C.POINTER(Buffer), C.c_size_t]
    library.muxrt_graph_run.restype = C.c_char_p
    if copy_bytes := getattr(library, "muxrt_graph_copy_bytes", None):
        copy_bytes.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]
        copy_bytes.restype = None
    library.muxrt_graph_close.argtypes = [C.c_void_p]
    library.muxrt_graph_close.restype = None
    (device,) = plan["compute"]
    kind, bdf = device.split(":", 1)
    if kind != "npu":
        raise ValueError("expected an Intel NPU plan")
    loaded = {key: Graph(library, bdf, spec) for key, spec in graphs.items()}
    context = {"storage": storage, "graphs": loaded}
    if plan.get("fixed_memory") is not None:
        warm = library.muxrt_graph_fixed_ready
        warm.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        warm.restype = C.c_char_p
        total = 0
        for graph in loaded.values():
            size = C.c_uint64()
            checked(warm(graph.handle, C.byref(size)))
            total += size.value
        if total > plan["resident_mib"]["cpu:0"] << 20:
            raise ValueError("resident NPU graphs exceed the package's shared host budget")
        context["fixed_memory"] = {"backend": "intel-package-graphs", "resident_graphs": len(loaded),
                                   "backed_bytes": total}
    return context
