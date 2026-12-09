"""Operator capabilities: versioned operator contracts, the implementations providers offer
for them, and the lock a load resolves them into.

Ownership:

* a provider (a device or operator plugin) holds the implementations and declares, per
  contract such as ``paged_attn@1``, the dtypes, layouts and largest token bucket each one
  serves (``Capability``), plus the digest of its source; the declaration lives in a
  ``muxrt-operators.json`` beside the provider's ``muxrt-plugin.json``;
* a package imports the contracts it needs (``Requirement``), with the dtype, layout and
  bucket it will run at and, optionally, the generic implementation to fall back to;
* this module resolves requirements against capabilities (``resolve``) and owns the result;
* the artifact keeps the result as its lock (``Lock``): contract -> implementation,
  provider and digest, or the fallback and the reason it was taken.

Candidates are tried in the order given, so the caller lists providers by preference. All
requirements on one contract must be met by the same implementation. A contract no
candidate serves takes the requirement's fallback; without one the load is rejected with
the reason each candidate failed. The Rust twin is ``plugin_core::operators``; both read the
cases in ``tests/operator_cases.json`` of that crate, and every reason string matches.
Resolution is opt-in: nothing calls it unless a package declares requirements. This module
must not import a device library or a plugin.

Quantized weights: a requirement may name the ``quant`` key of its weights (for example
``awq_int4/g128/float16``, see ``runtime.quant_format``). Only a capability or fallback that
lists that key in its ``quants`` serves it; nothing dequantizes implicitly. A requirement
without ``quant`` resolves as before.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

LOCK_VERSION = 1
RECEIPT_FIELDS = ("contract", "implementation", "provider", "digest", "fallback_reason")
DECLARATION = "muxrt-operators.json"
MANIFEST = "muxrt-plugin.json"
_U32_MAX = 2**32 - 1


def _quote(text):
    return json.dumps(text, ensure_ascii=False)


def _quote_list(items):
    return "[" + ", ".join(_quote(x) for x in items) + "]"


@dataclass(frozen=True, order=True)
class OpContract:
    name: str
    version: int

    def __str__(self):
        return f"{self.name}@{self.version}"


def parse_contract(text):
    """``name@version`` with a lowercase name and a positive version."""
    if not isinstance(text, str) or "@" not in text:
        raise ValueError(f"operator contract {_quote(str(text))} is not name@version")
    name, version = text.split("@", 1)
    if not (name and name[0].isascii() and name[0].islower()
            and all(c.isascii() and (c.islower() or c.isdigit() or c == "_") for c in name)):
        raise ValueError(f"operator contract name {_quote(name)} must be lowercase letters, "
                         "digits and underscores")
    if not (version and version.isascii() and version.isdigit() and not version.startswith("0")):
        raise ValueError(f"operator contract {_quote(text)} needs a positive version")
    if int(version) > _U32_MAX:
        raise ValueError(f"operator contract {_quote(text)} has an invalid version")
    return OpContract(name, int(version))


def _from_dict(cls, data, what):
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{what} has unknown fields {unknown}")
    return data


def _text(value, what):
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string")
    return value


def _count(value, what):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U32_MAX:
        raise ValueError(f"{what} must be a non-negative integer")
    return value


def _texts(value, what):
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"{what} must be a list of strings")
    return tuple(value)


@dataclass(frozen=True)
class Capability:
    """One implementation a provider offers for one contract."""

    contract: str
    implementation: str
    provider: str
    digest: str
    dtypes: tuple
    layouts: tuple
    max_tokens: int = None  # the largest token bucket served; ``None`` serves any
    quants: tuple = ()  # quantization keys whose packed weights it reads

    @classmethod
    def from_dict(cls, data):
        data = _from_dict(cls, data, "operator capability")
        return cls(**{k: _text(data.get(k), f"capability {k}")
                      for k in ("contract", "implementation", "provider", "digest")},
                   dtypes=_texts(data.get("dtypes"), "capability dtypes"),
                   layouts=_texts(data.get("layouts"), "capability layouts"),
                   max_tokens=_count(data.get("max_tokens"), "capability max_tokens"),
                   quants=_texts(data.get("quants", []), "capability quants"))

    def as_dict(self):
        out = asdict(self)
        out["dtypes"], out["layouts"] = list(self.dtypes), list(self.layouts)
        if self.quants:
            out["quants"] = list(self.quants)
        else:
            del out["quants"]
        return out


@dataclass(frozen=True)
class Fallback:
    """The generic implementation a requirement runs when no provider serves it."""

    implementation: str
    digest: str
    quants: tuple = ()  # quantization keys it reads; it never dequantizes others

    @classmethod
    def from_dict(cls, data):
        data = _from_dict(cls, data, "operator fallback")
        return cls(_text(data.get("implementation"), "fallback implementation"),
                   _text(data.get("digest"), "fallback digest"),
                   _texts(data.get("quants", []), "fallback quants"))

    def as_dict(self):
        out = {"implementation": self.implementation, "digest": self.digest}
        if self.quants:
            out["quants"] = list(self.quants)
        return out


@dataclass(frozen=True)
class Requirement:
    """One contract a package imports, at the dtype, layout and bucket it will run."""

    contract: str
    dtype: str
    layout: str
    tokens: int = None
    fallback: Fallback = None
    quant: str = None  # the quantization key of the weights it reads

    @classmethod
    def from_dict(cls, data):
        data = _from_dict(cls, data, "operator requirement")
        fallback, quant = data.get("fallback"), data.get("quant")
        return cls(_text(data.get("contract"), "requirement contract"),
                   _text(data.get("dtype"), "requirement dtype"),
                   _text(data.get("layout"), "requirement layout"),
                   _count(data.get("tokens"), "requirement tokens"),
                   None if fallback is None else Fallback.from_dict(fallback),
                   None if quant is None else _text(quant, "requirement quant"))

    def as_dict(self):
        out = {"contract": self.contract, "dtype": self.dtype, "layout": self.layout,
               "tokens": self.tokens,
               "fallback": None if self.fallback is None else self.fallback.as_dict()}
        if self.quant is not None:
            out["quant"] = self.quant
        return out


@dataclass(frozen=True)
class Choice:
    """The lock record for one contract; it doubles as the load receipt row."""

    contract: str
    implementation: str
    provider: str  # ``None`` for a fallback
    digest: str
    fallback_reason: str = None  # ``None`` for a provider's implementation

    @classmethod
    def from_dict(cls, data):
        data = _from_dict(cls, data, "operator lock entry")
        missing = [f.name for f in fields(cls) if f.name not in data]
        if missing:
            raise ValueError(f"operator lock entry is missing {missing}")
        optional = lambda k: None if data[k] is None else _text(data[k], f"lock {k}")
        return cls(_text(data["contract"], "lock contract"),
                   _text(data["implementation"], "lock implementation"),
                   optional("provider"), _text(data["digest"], "lock digest"),
                   optional("fallback_reason"))

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Rejection:
    """A contract the load cannot serve, and why."""

    contract: str
    reason: str

    def as_dict(self):
        return asdict(self)


class OperatorRejected(ValueError):
    """The load cannot serve its operator contracts; ``rejections`` says which and why."""

    def __init__(self, rejections):
        self.rejections = list(rejections)
        super().__init__("; ".join(f"{r.contract}: {r.reason}" for r in self.rejections))


def _validate_capability(cap):
    contract = parse_contract(cap.contract)
    if not (cap.implementation and cap.provider and cap.digest):
        raise ValueError(f"{contract}: a capability needs an implementation, a provider and a digest")
    if not (cap.dtypes and cap.layouts):
        raise ValueError(f"{contract}: {cap.provider} declares no dtypes or no layouts")
    if cap.max_tokens == 0:
        raise ValueError(f"{contract}: {cap.provider} serves no tokens")
    return contract


def _mismatch(cap, req):
    """Why ``cap`` cannot serve ``req``, or ``None`` when it can."""
    if req.dtype not in cap.dtypes:
        return f"dtype {req.dtype} not in {_quote_list(cap.dtypes)}"
    if req.layout not in cap.layouts:
        return f"layout {req.layout} not in {_quote_list(cap.layouts)}"
    if req.quant is not None and req.quant not in cap.quants:
        return f"quant {req.quant} not in {_quote_list(cap.quants)}"
    if req.tokens is not None and cap.max_tokens is not None and req.tokens > cap.max_tokens:
        return f"{req.tokens} tokens > bucket {cap.max_tokens}"
    return None


def resolve(requirements, capabilities):
    """Resolve every requirement against ``capabilities``, listed by preference.

    Returns the ``Lock``; raises ``OperatorRejected`` when any contract cannot be served.
    """
    groups, rejections = {}, []
    for req in requirements:
        try:
            groups.setdefault(parse_contract(req.contract), []).append(req)
        except ValueError as e:
            rejections.append(Rejection(req.contract, str(e)))
    offered = []
    for cap in capabilities:
        try:
            offered.append((_validate_capability(cap), cap))
        except ValueError as e:
            rejections.append(Rejection(cap.contract, str(e)))
    operators = {}
    for contract in sorted(groups):
        reqs, key = groups[contract], str(contract)
        reasons, other_versions, chosen = [], [], None
        for offer, cap in offered:
            if offer.name != contract.name:
                continue
            if offer.version != contract.version:
                other_versions.append(f"{cap.provider}: offers {offer}")
                continue
            why = next((w for w in (_mismatch(cap, r) for r in reqs) if w is not None), None)
            if why is None:
                chosen = cap
                break
            reasons.append(f"{cap.provider}/{cap.implementation}: {why}")
        if chosen is not None:
            operators[key] = Choice(key, chosen.implementation, chosen.provider, chosen.digest)
            continue
        reasons.extend(other_versions)
        reason = "; ".join(reasons) if reasons else "no provider offers it"
        fallbacks = [r.fallback for r in reqs if r.fallback is not None]
        same = bool(fallbacks) and all(f == fallbacks[0] for f in fallbacks)
        unserved = next((r.quant for r in reqs if same and r.quant is not None
                         and r.quant not in fallbacks[0].quants), None)
        if unserved is not None:
            f = fallbacks[0]
            rejections.append(Rejection(key, f"{reason}; fallback {f.implementation}: quant "
                                             f"{unserved} not in {_quote_list(f.quants)}, "
                                             "no implicit dequantization"))
        elif not fallbacks:
            rejections.append(Rejection(key, reason))
        elif any(f != fallbacks[0] for f in fallbacks):
            rejections.append(Rejection(key, "requirements name different fallbacks"))
        else:
            operators[key] = Choice(key, fallbacks[0].implementation, None, fallbacks[0].digest,
                                    reason)
    if rejections:
        raise OperatorRejected(rejections)
    return Lock(operators)


@dataclass(frozen=True)
class Lock:
    """The artifact's operator lock: one choice per contract."""

    operators: dict
    version: int = LOCK_VERSION

    def as_dict(self):
        return {"version": self.version,
                "operators": {k: self.operators[k].as_dict() for k in sorted(self.operators)}}

    def to_json(self):
        return json.dumps(self.as_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {"version", "operators"}:
            raise ValueError("operator lock needs exactly a version and operators")
        if data["version"] != LOCK_VERSION:
            raise ValueError(f"operator lock version {data['version']} is not {LOCK_VERSION}")
        if not isinstance(data["operators"], dict):
            raise ValueError("operator lock operators must be an object")
        operators = {}
        for key, entry in data["operators"].items():
            choice = Choice.from_dict(entry)
            if str(parse_contract(key)) != key or choice.contract != key:
                raise ValueError(f"operator lock entry {_quote(key)} names contract "
                                 f"{_quote(choice.contract)}")
            if (choice.provider is None) == (choice.fallback_reason is None):
                raise ValueError(f"{key}: a lock entry is either a provider's implementation "
                                 "or a fallback")
            operators[key] = choice
        return cls(operators)

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    def check(self, fresh):
        """Rejections where ``fresh`` differs from this lock; empty when it still holds.

        A changed choice or digest means the artifact was locked against different
        implementations and must be locked again.
        """
        out = []
        for key, want in self.operators.items():
            got = fresh.operators.get(key)
            if got is None:
                out.append(Rejection(key, "no longer required"))
            elif got.implementation != want.implementation or got.provider != want.provider:
                out.append(Rejection(key, f"locked {want.implementation}, resolves to "
                                          f"{got.implementation}"))
            elif got.digest != want.digest:
                out.append(Rejection(key, f"{want.implementation} digest changed"))
        out.extend(Rejection(key, "not in the lock")
                   for key in sorted(fresh.operators) if key not in self.operators)
        return out

    def receipt(self):
        """One row per contract, in ``RECEIPT_FIELDS`` order."""
        return [{f: getattr(self.operators[k], f) for f in RECEIPT_FIELDS}
                for k in sorted(self.operators)]


def source_digest(path):
    """``sha256:<hex>`` of a provider's source file."""
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_declarations(plugin_dir):
    """Capabilities a provider declares in ``plugin_dir``; empty when it declares none.

    Each entry of ``muxrt-operators.json`` names its contract, implementation, ``source``
    (relative to the directory), dtypes, layouts, optional ``max_tokens`` and optional
    ``quants``. The provider is
    the manifest id; the digest is taken from the source, so editing it changes the lock.
    """
    plugin_dir = Path(plugin_dir)
    path = plugin_dir / DECLARATION
    if not path.is_file():
        return []
    manifest = json.loads((plugin_dir / MANIFEST).read_text())
    provider = manifest.get("id")
    if not isinstance(provider, str) or not provider:
        raise ValueError(f"{plugin_dir / MANIFEST} has no id")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"operators"} or not isinstance(data["operators"], list):
        raise ValueError(f"{path} must be {{\"operators\": [...]}}")
    out = []
    for entry in data["operators"]:
        if not isinstance(entry, dict) or "source" not in entry:
            raise ValueError(f"{path}: every operator names its source")
        entry = dict(entry)
        source = (plugin_dir / _text(entry.pop("source"), "operator source")).resolve()
        if plugin_dir.resolve() not in source.parents or not source.is_file():
            raise ValueError(f"{path}: source {source.name} is not a file in the provider")
        entry.update(provider=provider, digest=source_digest(source))
        out.append(Capability.from_dict(entry))
    return out


def resolve_for_load(requirements, plugin_dirs, lock_path=None):
    """Resolve ``requirements`` against the providers in ``plugin_dirs`` (by preference).

    With ``lock_path``: an existing lock must still hold, or ``OperatorRejected`` names what
    changed; a missing lock is written. Returns the lock.
    """
    requirements = [r if isinstance(r, Requirement) else Requirement.from_dict(r)
                    for r in requirements]
    capabilities = [cap for d in plugin_dirs for cap in load_declarations(d)]
    fresh = resolve(requirements, capabilities)
    if lock_path is None:
        return fresh
    lock_path = Path(lock_path)
    if lock_path.exists():
        locked = Lock.from_json(lock_path.read_text())
        changed = locked.check(fresh)
        if changed:
            raise OperatorRejected(changed)
        return locked
    lock_path.write_text(fresh.to_json() + "\n")
    return fresh
