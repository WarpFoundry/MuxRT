"""Named element types accepted by this provider's native graph ABI."""

from array import array
from math import prod
from pathlib import Path

FORMATS = {
    "fp32": "f",
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "int32": "i",
    "uint32": "I",
}


def port_format(port):
    dtype = port["dtype"]
    try:
        return FORMATS[dtype]
    except KeyError:
        raise ValueError(f"unsupported Intel NPU port dtype {dtype!r}") from None


def port_width(port):
    return array(port_format(port)).itemsize


def resident_storage(graphs, budget_mib=None):
    """Minimum retained graph and I/O bytes for one instance, including duplicate loads."""
    blob_bytes = port_bytes = 0
    for path, ports in graphs:
        blob_bytes += path if isinstance(path, int) else Path(path).stat().st_size
        for port in ports.values():
            shape = port["shape"]
            if not shape or any(type(dim) is not int or dim < 1 for dim in shape):
                raise ValueError("NPU graph port requires positive fixed dimensions")
            port_bytes += prod(shape) * port_width(port)
    if budget_mib is not None and blob_bytes + port_bytes > (budget_mib << 20):
        raise ValueError(
            f"NPU graphs need at least {blob_bytes + port_bytes} resident host bytes, budget {budget_mib << 20}"
        )
    return {"blob_bytes": blob_bytes, "port_bytes": port_bytes}
