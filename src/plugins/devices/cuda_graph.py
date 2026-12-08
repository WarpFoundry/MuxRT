"""Instance-local CUDA graphs for the resident vocabulary projection."""

from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass
class ProjectionBucket:
    weight: torch.Tensor
    static: torch.Tensor
    output: torch.Tensor
    graph: torch.cuda.CUDAGraph
    owned_bytes: int
    private_pool_bytes: int
    capture_ms: float
    replays: int = 0


@dataclass
class ReleasedBucket:
    mib: int
    eligible_at: float
    capture_ms: float
    misses: int = 0


class ProjectionGraphs:
    def __init__(self, buckets, bucket_mib=None, available_bytes=None):
        self.buckets = tuple(sorted(set(buckets)))
        if not self.buckets or min(self.buckets) < 1:
            raise ValueError("graph buckets must be positive")
        self.reservations = None
        if bucket_mib is not None:
            known = {str(bucket) for bucket in self.buckets}
            if not bucket_mib.keys() <= known or any(
                type(mib) is not int or mib < 0 for mib in bucket_mib.values()
            ):
                raise ValueError("invalid CUDA graph bucket reservation")
            self.reservations = {int(k): mib * 1048576 for k, mib in bucket_mib.items()}
            if sum(self.reservations.values()) > available_bytes:
                raise ValueError(
                    "CUDA graph buckets exceed resident memory after weights and cache"
                )
        self.entries = {}
        self.disabled = set()
        self.loans = {}
        self.missed_this_step = set()
        self.replays = 0
        self.capture_ms = 0.0

    @property
    def owned_bytes(self):
        return sum(entry.owned_bytes for entry in self.entries.values())

    def pool_quota_bytes(self):
        return sum(self.reservations.values()) - 1048576 * sum(
            loan.mib for loan in self.loans.values()
        )

    def requested_object(self):
        now = perf_counter()
        eligible = (
            bucket
            for bucket in self.missed_this_step
            if (loan := self.loans.get(bucket))
            and loan.misses >= 2
            and now >= loan.eligible_at
        )
        bucket = max(eligible, key=lambda b: self.loans[b].misses, default=None)
        if bucket is not None:
            return dict(
                object=f"projection/{bucket}", setup_ms=self.loans[bucket].capture_ms
            )
        return None

    def renew(self, object_id, mib):
        for bucket, loan in self.loans.items():
            if object_id == f"projection/{bucket}" and loan.mib == mib:
                del self.loans[bucket]
                return
        raise ValueError("no matching outstanding graph bucket loan")

    def bucket_report(self):
        return [
            dict(
                rows=key[-1],
                replays=e.replays,
                capture_ms=e.capture_ms,
                private_pool_bytes=e.private_pool_bytes,
                owned_bytes=e.owned_bytes,
            )
            for key, e in self.entries.items()
        ]

    def pinned_weight_storages(self):
        return {
            (str(e.weight.device), e.weight.untyped_storage().data_ptr())
            for e in self.entries.values()
        }

    def trim(self, target_bytes):
        """Revoke buckets at a worker safe point and confirm what left the allocator."""
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        removed = 0
        buckets = []
        released = {}
        confirmed = 0
        last_reserved = before

        # Prefer a cheaper and less used capture per byte returned.
        def value(key):
            e = self.entries[key]
            return (e.replays * e.capture_ms / e.owned_bytes, key[-1])

        for key in sorted(self.entries, key=value):
            entry = self.entries.pop(key)
            removed += entry.owned_bytes
            bucket = key[-1]
            buckets.append(bucket)
            recapture_ms = entry.capture_ms
            owned = entry.owned_bytes
            entry.graph.reset()
            del entry
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved()
            credit = min(owned, max(0, last_reserved - reserved)) // 1048576
            last_reserved = reserved
            confirmed += credit
            if self.reservations is not None and credit and bucket not in self.disabled:
                loan = self.loans.get(bucket)
                self.loans[bucket] = ReleasedBucket(
                    credit + (loan.mib if loan else 0),
                    perf_counter() + recapture_ms / 1000,
                    recapture_ms,
                )
                name = f"projection/{bucket}"
                released[name] = released.get(name, 0) + credit
            elif bucket not in self.loans:
                self.disabled.add(bucket)
            if confirmed * 1048576 >= target_bytes:
                break
        return dict(
            evicted_graph_buckets=buckets,
            removed_graph_bytes=removed,
            allocator_returned_bytes=max(0, before - last_reserved),
            released_mib=confirmed,
            released_objects_mib=released,
        )

    def _capture(self, weight, bucket):
        began = perf_counter()
        static = weight.new_zeros((bucket, weight.shape[1]))
        stream = torch.cuda.Stream(device=weight.device)
        stream.wait_stream(torch.cuda.current_stream(weight.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                torch.nn.functional.linear(static, weight)
        torch.cuda.current_stream(weight.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = torch.nn.functional.linear(static, weight)
        elapsed = (perf_counter() - began) * 1000
        self.capture_ms += elapsed
        # Each capture creates an exclusive private pool. The output is already
        # in that pool; the static input was allocated outside it. Weights have
        # a separate owner and are pinned only while the graph exists.
        pool = graph.pool()
        private = out.untyped_storage().nbytes() if torch.cuda.get_allocator_backend() == "cudaMallocAsync" else sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s.get("segment_pool_id") == pool and s["device"] == weight.device.index
        )
        owned = static.untyped_storage().nbytes() + max(
            private, out.untyped_storage().nbytes()
        )
        return ProjectionBucket(weight, static, out, graph, owned, private, elapsed)

    def project(self, hidden, weight):
        matrix = hidden.reshape(-1, hidden.shape[-1])
        bucket = next((n for n in self.buckets if n >= len(matrix)), None)
        if bucket is None:
            return torch.nn.functional.linear(hidden, weight)
        key = (
            weight.device,
            weight.data_ptr(),
            weight.dtype,
            weight.shape,
            weight.stride(),
            bucket,
        )
        if key not in self.entries:
            if bucket in self.loans:
                self.missed_this_step.add(bucket)
                self.loans[bucket].misses += 1
                return torch.nn.functional.linear(hidden, weight)
            if bucket in self.disabled:
                return torch.nn.functional.linear(hidden, weight)
            limit = (
                self.reservations.get(bucket, 0)
                if self.reservations is not None
                else None
            )
            tensor_bytes = bucket * sum(weight.shape) * weight.element_size()
            # Reservations are per bucket, including any previous weight binding.
            if limit is not None:
                limit -= sum(
                    e.owned_bytes for k, e in self.entries.items() if k[-1] == bucket
                )
                if tensor_bytes > limit:
                    return torch.nn.functional.linear(hidden, weight)
            try:
                entry = self._capture(weight, bucket)
            except torch.OutOfMemoryError:
                entry = None
            if entry is None or (
                limit is not None
                and (not entry.private_pool_bytes or entry.owned_bytes > limit)
            ):
                self.disabled.add(bucket)
                if entry is not None:
                    entry.graph.reset()
                    del entry
                torch.cuda.empty_cache()
                return torch.nn.functional.linear(hidden, weight)
            self.entries[key] = entry
        entry = self.entries[key]
        entry.static[: len(matrix)].copy_(matrix)
        entry.graph.replay()
        entry.replays += 1
        self.replays += 1
        # The caller owns the result across future replays.
        return (
            entry.output[: len(matrix)]
            .clone()
            .reshape(*hidden.shape[:-1], weight.shape[0])
        )
