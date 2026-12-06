"""Optional ABI 1 result encoder for workers producing dense numeric arrays."""

from itertools import repeat
from operator import is_

from pydantic_core import to_json

from runtime.worker_frames import encode_frame


def _plain_json(value):
    kind = type(value)
    if kind is list or kind is tuple:
        if value and type(value[0]) is float:
            return all(map(is_, map(type, value), repeat(float)))
        return all(map(_plain_json, value))
    if kind is dict:
        return all(type(key) is str and _plain_json(item) for key, item in value.items())
    if kind is int:
        return -(1 << 63) <= value < 1 << 64
    return kind is float or kind is str or kind is bool or value is None


def encode(value):
    """Use native formatting for plain JSON. Preserve the ABI encoder's error semantics."""
    try:
        if _plain_json(value):
            wire = to_json(value, inf_nan_mode="constants")
            # The standard encoder rejects non-finite floats. Strings containing
            # either spelling also take that path and retain their original text.
            if b"NaN" not in wire and b"Infinity" not in wire:
                return wire.decode("utf-8")
    except (ValueError, RecursionError):
        pass
    return encode_frame(value)
