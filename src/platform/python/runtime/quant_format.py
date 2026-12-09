"""Quantization format: what an artifact's packed weights are, and which kernels read them.

Ownership:

* the artifact holds the format: its manifest carries a ``"quant"`` object (``QuantScheme``)
  naming the scheme, bit width, grouping, scale dtype, packed layout and zero point;
* a package stamps the scheme's ``key`` onto the operator requirements that read those
  weights (``stamp``), so ``runtime.operator_registry.resolve`` only picks a capability or
  fallback that lists the key; nothing dequantizes implicitly;
* a device backend may repack the weights at load into the layout its kernel reads; it owns
  the repacked bytes, this module records the layouts and digests before and after
  (``repack``);
* the load receipt (``receipt``) lists the scheme and, per stamped contract, the kernel the
  lock chose.

The engine receives quantized artifacts; it does not quantize. This module must not import a
device library or a plugin.
"""
import hashlib
from dataclasses import dataclass, replace

from runtime.operator_registry import Requirement

BITS = (2, 3, 4, 5, 6, 8)
PER_CHANNEL = "channel"
_FIELDS = {"scheme", "bits", "group_size", "scale_dtype", "layout", "zero_point"}
_REQUIRED = _FIELDS - {"zero_point"}


def _name(value, what):
    if not (isinstance(value, str) and value and value[0].isascii() and value[0].islower()
            and all(c.isascii() and (c.islower() or c.isdigit() or c in "_-") for c in value)):
        raise ValueError(f"quant {what} {value!r} must be lowercase letters, digits, _ or -")
    return value


@dataclass(frozen=True)
class QuantScheme:
    """The packed-weight format an artifact declares."""

    scheme: str  # the algorithm family, e.g. ``awq`` or ``gptq``
    bits: int
    group_size: object  # a positive power of two, or ``PER_CHANNEL``
    scale_dtype: str
    layout: str  # the packed layout the artifact stores
    zero_point: str = None  # the zero-point dtype; ``None`` for a symmetric scheme

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("quant must be an object")
        unknown = sorted(set(data) - _FIELDS)
        if unknown:
            raise ValueError(f"quant has unknown fields {unknown}")
        missing = sorted(_REQUIRED - set(data))
        if missing:
            raise ValueError(f"quant is missing {missing}")
        bits = data["bits"]
        if isinstance(bits, bool) or bits not in BITS:
            raise ValueError(f"quant bits {bits!r} is not one of {list(BITS)}")
        group = data["group_size"]
        if group != PER_CHANNEL and (isinstance(group, bool) or not isinstance(group, int)
                                     or group < 2 or group & (group - 1)):
            raise ValueError(f"quant group_size {group!r} is not a power of two >= 2 "
                             f"or {PER_CHANNEL!r}")
        zero = data.get("zero_point")
        return cls(_name(data["scheme"], "scheme"), bits, group,
                   _name(data["scale_dtype"], "scale_dtype"), _name(data["layout"], "layout"),
                   None if zero is None else _name(zero, "zero_point"))

    @classmethod
    def from_manifest(cls, manifest):
        """The manifest's scheme, or ``None`` for an unquantized artifact."""
        quant = manifest.get("quant") if isinstance(manifest, dict) else None
        return None if quant is None else cls.from_dict(quant)

    @property
    def key(self):
        """The name operator capabilities list in ``quants``, e.g. ``awq_int4/g128/float16``."""
        group = "ch" if self.group_size == PER_CHANNEL else f"g{self.group_size}"
        return f"{self.scheme}_int{self.bits}/{group}/{self.scale_dtype}"

    def as_dict(self):
        out = {"scheme": self.scheme, "bits": self.bits, "group_size": self.group_size,
               "scale_dtype": self.scale_dtype, "layout": self.layout}
        if self.zero_point is not None:
            out["zero_point"] = self.zero_point
        return out


def stamp(requirements, scheme, contracts=None):
    """``requirements`` with the scheme's key on those reading quantized weights.

    ``contracts`` names them; ``None`` stamps every requirement. A requirement already naming
    a different key is an error: one artifact has one format.
    """
    out = []
    for req in requirements:
        req = req if isinstance(req, Requirement) else Requirement.from_dict(req)
        if scheme is None or (contracts is not None and req.contract not in contracts):
            out.append(req)
            continue
        if req.quant not in (None, scheme.key):
            raise ValueError(f"{req.contract}: requirement names quant {req.quant}, "
                             f"the artifact is {scheme.key}")
        out.append(replace(req, quant=scheme.key))
    return out


def _digest(data):
    return "sha256:" + hashlib.sha256(bytes(data)).hexdigest()


@dataclass(frozen=True)
class Repack:
    """One tensor repacked at load: the layouts and digests before and after."""

    tensor: str
    from_layout: str
    to_layout: str
    before: str
    after: str

    def as_dict(self):
        return {"tensor": self.tensor, "from_layout": self.from_layout,
                "to_layout": self.to_layout, "before": self.before, "after": self.after}


def repack(scheme, tensor, data, to_layout, transform):
    """Run a backend's ``transform(data) -> bytes`` and record it; returns ``(bytes, Repack)``.

    The backend owns the transform and the result; an empty result or an unchanged layout name
    is an error, since a repack that changes nothing should not be recorded as one.
    """
    to_layout = _name(to_layout, "layout")
    if to_layout == scheme.layout:
        raise ValueError(f"{tensor}: repack to {to_layout} keeps the artifact layout")
    out = transform(data)
    if not isinstance(out, (bytes, bytearray, memoryview)) or not len(out):
        raise ValueError(f"{tensor}: repack to {to_layout} returned no bytes")
    return bytes(out), Repack(tensor, scheme.layout, to_layout, _digest(data), _digest(out))


def receipt(scheme, requirements, lock, repacks=()):
    """The load receipt's quantization section; ``None`` for an unquantized artifact.

    Lists, per contract a stamped requirement reads, the kernel the lock chose. A contract
    stamped but missing from the lock is an error, as is a requirement naming another key.
    """
    if scheme is None:
        return None
    kernels = {}
    for req in requirements:
        if req.quant is None:
            continue
        if req.quant != scheme.key:
            raise ValueError(f"{req.contract}: requirement names quant {req.quant}, "
                             f"the artifact is {scheme.key}")
        choice = lock.operators.get(req.contract)
        if choice is None:
            raise ValueError(f"{req.contract}: quantized contract is not in the lock")
        kernels[req.contract] = {"contract": req.contract, "implementation": choice.implementation,
                                 "provider": choice.provider, "digest": choice.digest,
                                 "fallback_reason": choice.fallback_reason}
    return {"key": scheme.key, "format": scheme.as_dict(),
            "kernels": [kernels[k] for k in sorted(kernels)],
            "repacks": [r.as_dict() for r in repacks]}
