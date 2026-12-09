"""Step-level graph buckets: which batch widths are captured, what they cost, when they replay.

A device plugin may capture a whole decode step as one graph per batch-width bucket. The
bucket contract is shared by every target:

* ``GraphBucket`` declares a captured width, the MiB the captured graph holds and its ports
  in the same ``{name: {"dtype", "shape", "direction"}}`` form a precompiled graph context
  declares (dimension 0 of each port is the batch width);
* ``StepGraphPlan`` admits buckets against cache management: each admitted bucket's MiB is
  revoked from the page pool (or charged to a byte budget) and returned when the bucket is
  released, so graph memory and KV pages share one grant. A bucket that does not fit is not
  captured;
* ``select(width)`` names the smallest admitted bucket at least ``width`` wide, or a fallback
  reason; a fallback runs the step operator by operator, never fails it.

Receipt field names match the graph group of ``logits_diff.py metrics``. This module must
not import a device library or a plugin.
"""
from dataclasses import dataclass

RECEIPT_FIELDS = ("graph_hits", "graph_misses", "graph_mib")
DIRECTIONS = ("input", "output")
MIB = 1 << 20


@dataclass(frozen=True)
class GraphBucket:
    """A captured batch width, the MiB its graph holds and its ports."""

    width: int
    mib: int
    ports: tuple = ()

    def __post_init__(self):
        if type(self.width) is not int or self.width < 1:
            raise ValueError("graph bucket width must be a positive integer")
        if type(self.mib) is not int or self.mib < 0:
            raise ValueError("graph bucket memory must be a non-negative integer MiB")
        ports = self.ports.items() if isinstance(self.ports, dict) else self.ports
        normal = []
        for name, port in sorted(dict(ports).items()):
            port = dict(port)
            shape = tuple(port["shape"])
            if port.get("direction") not in DIRECTIONS:
                raise ValueError(f"graph port {name} needs direction input or output")
            if not shape or shape[0] != self.width:
                raise ValueError(f"graph port {name} must lead with the bucket width "
                                 f"{self.width}")
            if any(type(d) is not int or d < 1 for d in shape):
                raise ValueError(f"graph port {name} has an invalid shape")
            normal.append((name, (("direction", port["direction"]), ("dtype", port["dtype"]),
                                  ("shape", shape))))
        object.__setattr__(self, "ports", tuple(normal))

    @classmethod
    def from_dict(cls, value):
        unknown = set(value) - {"width", "mib", "ports"}
        if unknown:
            raise ValueError(f"unknown graph bucket fields: {sorted(unknown)}")
        return cls(value["width"], value["mib"], value.get("ports", {}))

    def port_map(self):
        return {name: {k: list(v) if k == "shape" else v for k, v in port}
                for name, port in self.ports}

    def as_dict(self):
        return {"width": self.width, "mib": self.mib, "ports": self.port_map()}


@dataclass(frozen=True)
class Selection:
    """The bucket a step of ``width`` replays, or why it runs operator by operator."""

    width: int
    bucket: GraphBucket = None
    reason: str = None

    @property
    def hit(self):
        return self.bucket is not None


class StepGraphPlan:
    """Admit buckets against the pool or byte budget and select one per step.

    ``pool`` is a ``runtime.cache.pool.PagePool``: each admitted bucket revokes its MiB from
    the pool's grant. Without a pool, ``budget_bytes`` (None for unlimited) bounds the sum.
    Buckets are admitted narrowest first, since narrow steps are the common decode case.
    """

    def __init__(self, buckets, pool=None, budget_bytes=None):
        buckets = [b if isinstance(b, GraphBucket) else GraphBucket.from_dict(b)
                   for b in buckets]
        widths = [b.width for b in buckets]
        if len(set(widths)) != len(widths):
            raise ValueError("graph buckets must have distinct widths")
        self.pool, self.budget_bytes = pool, budget_bytes
        self.admitted, self.skipped, self.disabled = [], {}, {}
        self.hits = self.misses = 0
        self.reasons = {}
        for bucket in sorted(buckets, key=lambda b: b.width):
            if self._charge(bucket.mib):
                self.admitted.append(bucket)
            else:
                self.skipped[bucket.width] = "memory"

    def _charge(self, mib):
        if not mib:
            return True
        if self.pool is not None:
            revoked = self.pool.revoke(mib)
            if revoked == mib:
                return True
            if revoked:
                self.pool.grow(revoked)
            return False
        if self.budget_bytes is None or self.mib * MIB + mib * MIB <= self.budget_bytes:
            return True
        return False

    @property
    def mib(self):
        return sum(b.mib for b in self.admitted)

    def disable(self, width, reason):
        """Stop replaying the bucket of ``width`` (for example, its capture failed)."""
        bucket = next((b for b in self.admitted if b.width == width), None)
        if bucket is None:
            raise KeyError(f"no admitted graph bucket of width {width}")
        self.admitted.remove(bucket)
        self.disabled[width] = reason
        if self.pool is not None and bucket.mib:
            self.pool.grow(bucket.mib)

    def release(self):
        """Return every admitted bucket's memory to cache management."""
        for bucket in list(self.admitted):
            self.disable(bucket.width, "released")

    def select(self, width):
        if type(width) is not int or width < 1:
            raise ValueError("step width must be a positive integer")
        bucket = next((b for b in self.admitted if b.width >= width), None)
        if bucket is not None:
            return Selection(width, bucket)
        if not self.admitted:
            return Selection(width, reason="no_buckets")
        return Selection(width, reason="wider_than_buckets")

    def record(self, selection):
        if selection.hit:
            self.hits += 1
        else:
            self.misses += 1
            self.reasons[selection.reason] = self.reasons.get(selection.reason, 0) + 1
        return selection

    def receipt(self):
        return {"graph_hits": self.hits, "graph_misses": self.misses, "graph_mib": self.mib,
                "buckets": [b.as_dict() for b in self.admitted],
                "skipped": {str(w): r for w, r in sorted({**self.skipped,
                                                          **self.disabled}.items())},
                "fallbacks": dict(sorted(self.reasons.items()))}
