"""Target-specific step programs: declaration, load-time admission and per-step choice.

An artifact may ship precompiled whole-step programs under ``programs/<target>/``, one JSON
declaration per program next to the file it names::

    {"name": "decode", "file": "decode.bin", "digest": "sha256:<hex>",
     "state_spec_digest": "<hex>", "weight_layout": "dense", "yield": "layer", "mib": 640,
     "buckets": [{"width": 1, "worst_step_us": 900}, {"width": 8, "worst_step_us": 2400}]}

At load the executor checks each declaration against what the program was built for and
what the scheduler granted:

* the file digest, the package's state spec digest (``runtime.state_spec.digest``) and the
  weight layout must match exactly;
* the program's MiB must fit ``ProgramGrant.mib``, it must yield at least as finely as the
  grant asks (``layer`` is finer than ``step``), and buckets whose worst step exceeds
  ``ProgramGrant.max_step_us`` are dropped.

The first program, in name order, that keeps at least one bucket is chosen. Anything else
falls back to the generic operator path and the receipt says why; a mismatch never fails
the load. Yield points and budgets stay with the scheduler: the grant is read, never
changed. This module must not import a device library or a plugin, and names no target.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

YIELDS = ("step", "layer")  # coarse to fine
_FIELDS = {"name", "file", "digest", "state_spec_digest", "weight_layout", "yield", "mib",
           "buckets"}
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_HEX = re.compile(r"[0-9a-f]{64}")


def _positive(value, what):
    if type(value) is not int or value < 1:
        raise ValueError(f"{what} must be a positive integer")
    return value


@dataclass(frozen=True)
class ProgramBucket:
    width: int
    worst_step_us: int

    def as_dict(self):
        return {"width": self.width, "worst_step_us": self.worst_step_us}


@dataclass(frozen=True)
class StepProgram:
    name: str
    file: str
    digest: str
    state_spec_digest: str
    weight_layout: str
    yield_granularity: str
    mib: int
    buckets: tuple

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("step program declaration must be an object")
        unknown, missing = set(data) - _FIELDS, _FIELDS - set(data)
        if unknown:
            raise ValueError(f"unknown step program fields: {sorted(unknown)}")
        if missing:
            raise ValueError(f"step program missing fields: {sorted(missing)}")
        name = data["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"step program name {name!r} is not a lowercase identifier")
        file = data["file"]
        path = PurePosixPath(file) if isinstance(file, str) else None
        if not file or path is None or path.is_absolute() or ".." in path.parts \
                or len(path.parts) != 1:
            raise ValueError(f"step program {name} file must be a plain name beside it")
        if not isinstance(data["digest"], str) or not _DIGEST.fullmatch(data["digest"]):
            raise ValueError(f"step program {name} digest must be sha256:<64 hex>")
        spec = data["state_spec_digest"]
        if not isinstance(spec, str) or not _HEX.fullmatch(spec):
            raise ValueError(f"step program {name} state_spec_digest must be 64 hex")
        layout = data["weight_layout"]
        if not isinstance(layout, str) or not _NAME.fullmatch(layout):
            raise ValueError(f"step program {name} weight_layout must be a lowercase name")
        if data["yield"] not in YIELDS:
            raise ValueError(f"step program {name} yield must be one of {YIELDS}")
        if type(data["mib"]) is not int or data["mib"] < 0:
            raise ValueError(f"step program {name} mib must be a non-negative integer")
        rows = data["buckets"]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"step program {name} declares no buckets")
        buckets = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"width", "worst_step_us"}:
                raise ValueError(f"step program {name} bucket needs width and worst_step_us")
            buckets.append(ProgramBucket(_positive(row["width"], f"{name} bucket width"),
                                         _positive(row["worst_step_us"],
                                                   f"{name} bucket worst_step_us")))
        widths = [b.width for b in buckets]
        if len(set(widths)) != len(widths):
            raise ValueError(f"step program {name} repeats a bucket width")
        return cls(name, file, data["digest"], spec, layout, data["yield"], data["mib"],
                   tuple(sorted(buckets, key=lambda b: b.width)))

    def as_dict(self):
        return {"name": self.name, "file": self.file, "digest": self.digest,
                "state_spec_digest": self.state_spec_digest,
                "weight_layout": self.weight_layout, "yield": self.yield_granularity,
                "mib": self.mib, "buckets": [b.as_dict() for b in self.buckets]}


@dataclass(frozen=True)
class ProgramGrant:
    """What the scheduler allows a step program; ``None`` leaves a dimension unbounded."""

    mib: int = None
    max_step_us: int = None
    yield_granularity: str = "step"

    def __post_init__(self):
        if self.yield_granularity not in YIELDS:
            raise ValueError(f"grant yield must be one of {YIELDS}")


def _target(target):
    if not isinstance(target, str) or not _NAME.fullmatch(target):
        raise ValueError(f"program target {target!r} is not a lowercase identifier")
    return target


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def load(root, target):
    """``[(program, file path)]`` declared under ``root/programs/<target>``, in name order.

    A malformed declaration is an error; an absent directory declares nothing."""
    folder = Path(root) / "programs" / _target(target)
    if not folder.is_dir():
        return []
    out, names = [], set()
    for path in sorted(folder.glob("*.json")):
        program = StepProgram.from_dict(json.loads(path.read_text()))
        if program.name in names:
            raise ValueError(f"step program {program.name} is declared twice for {target}")
        names.add(program.name)
        out.append((program, folder / program.file))
    return sorted(out, key=lambda p: p[0].name)


def _check(program, path, state_digest, weight_layout, grant):
    """Admitted buckets, or a fallback reason."""
    if path is not None:
        if not Path(path).is_file():
            return None, f"file {program.file} is missing"
        actual = file_digest(path)
        if actual != program.digest:
            return None, f"file digest {actual} != declared {program.digest}"
    if state_digest is None:
        return None, "package declares no state spec"
    if program.state_spec_digest != state_digest:
        return None, f"state spec {program.state_spec_digest[:12]} != package {state_digest[:12]}"
    if program.weight_layout != weight_layout:
        return None, f"weight layout {program.weight_layout} != artifact {weight_layout}"
    if grant.mib is not None and program.mib > grant.mib:
        return None, f"needs {program.mib} MiB, grant {grant.mib} MiB"
    if YIELDS.index(program.yield_granularity) < YIELDS.index(grant.yield_granularity):
        return None, f"yields per {program.yield_granularity}, grant needs per " \
                     f"{grant.yield_granularity}"
    buckets = tuple(b for b in program.buckets
                    if grant.max_step_us is None or b.worst_step_us <= grant.max_step_us)
    if not buckets:
        worst = min(b.worst_step_us for b in program.buckets)
        return None, f"fastest bucket {worst} us over grant {grant.max_step_us} us"
    return buckets, None


class ProgramChoice:
    """The program the executor runs for ``target``, or why it uses the operator path."""

    def __init__(self, target, program, buckets, path, rejected):
        self.target, self.program, self.buckets, self.path = target, program, buckets, path
        self.rejected = rejected
        self.hits = self.misses = 0

    @property
    def chosen(self):
        return self.program is not None

    @property
    def fallback_reason(self):
        if self.chosen:
            return None
        if not self.rejected:
            return f"no programs for target {self.target}"
        return "; ".join(f"{name}: {reason}" for name, reason in self.rejected)

    def select(self, width):
        """The bucket that runs a step ``width`` wide, or ``None`` for the operator path."""
        bucket = next((b for b in self.buckets if b.width >= width), None) \
            if self.chosen else None
        if bucket is None:
            self.misses += 1
        else:
            self.hits += 1
        return bucket

    def receipt(self):
        return {"target": self.target,
                "program": self.program.name if self.chosen else None,
                "digest": self.program.digest if self.chosen else None,
                "buckets": [b.as_dict() for b in self.buckets],
                "fallback_reason": self.fallback_reason,
                "rejected": {name: reason for name, reason in self.rejected},
                "program_hits": self.hits, "program_misses": self.misses}


def choose(target, programs, state_digest, weight_layout, grant):
    """Pick the first program in ``programs`` (``[(program, path or None)]``) that passes.

    ``state_digest`` is ``runtime.state_spec.digest(plan["state_spec"])``; ``weight_layout``
    is the artifact's layout (``"dense"`` when unquantized)."""
    _target(target)
    rejected = []
    for program, path in sorted(programs, key=lambda p: p[0].name):
        buckets, reason = _check(program, path, state_digest, weight_layout, grant)
        if reason is None:
            return ProgramChoice(target, program, buckets, path, rejected)
        rejected.append((program.name, reason))
    return ProgramChoice(target, None, (), None, rejected)
