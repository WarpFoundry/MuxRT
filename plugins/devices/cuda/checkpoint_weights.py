"""Read-only named weights with a bounded streaming window on a CUDA executor."""

from collections.abc import Mapping
from time import perf_counter

from plugin_sdk.weights import MIB, WeightRenewal, WeightResidency

from plugins.devices.cuda.allocator_trim import trim_weights


def check_weight_budgets(plan, domain, cache, window):
    def capacity(row):
        return row.get("$device", row.get(domain, 0))

    work = [
        plan["work_mib"],
        *plan.get("phase_work_mib", {}).values(),
        *plan.get("batch_work_mib", []),
    ]
    if type(cache) is not int or not 0 <= cache <= capacity(plan["resident_mib"]):
        raise ValueError("checkpoint weight cache exceeds the resident budget")
    if (
        type(window) is not int
        or window <= 0
        or any(capacity(row) < window for row in work)
    ):
        raise ValueError(
            "checkpoint weight stream window exceeds the dispatch workspace"
        )


class CheckpointWeights(Mapping):
    """The caller owns reconstruction and bounds the number of live temporary weights."""

    @classmethod
    def from_plan(cls, plan, sizes, materialize, max_live):
        (domain,) = plan["compute"]
        options = plan["options"]
        cache = options.get("weight_cache_mib", plan["resident_mib"][domain])
        window = options["weight_stream_mib"]
        check_weight_budgets(plan, domain, cache, window)
        if type(max_live) is not int or max_live < 1:
            raise ValueError("streaming weights require a positive model lookup bound")
        return cls(domain, sizes, materialize, cache * MIB, window * MIB // max_live)

    def __init__(self, domain, sizes, materialize, budget, max_stream_tensor):
        import torch

        # Only trim and renewal can replace a published cache allocation.
        self.allocation_generation = 0
        self.domain = domain
        self.sizes = dict(sizes)
        self.materialize = materialize
        self.storage = WeightResidency({"cuda": budget})
        self.renewal = WeightRenewal(
            self.storage, "cuda", torch.cuda.synchronize, torch.cuda.empty_cache
        )
        self.pinned = set()
        # Large parameters must fit permanently. Admit them before optional weights.
        fixed = [k for k, size in sizes.items() if size > max_stream_tensor]
        if sum(sizes[k] for k in fixed) > budget:
            raise ValueError("fixed checkpoint weights exceed the GPU weight budget")
        for key in fixed:
            self._retain(key)
            self.pinned.update(self.storage.groups["cuda", key][1])
        self.rebuild_ms = 0.0
        self.rebuilt_bytes = 0
        # Time one pass across the streamable portion, including model-specific
        # conversion and transfer. Fixed weights and CUDA context setup are excluded.
        if len(fixed) < len(sizes):
            torch.cuda.synchronize()
            allocated = self.storage.bytes_by_device["cuda"]
            started = perf_counter()
            for key, size in sizes.items():
                if size <= max_stream_tensor and size <= self.storage.remaining["cuda"]:
                    self._retain(key)
            loaded = self.storage.bytes_by_device["cuda"] - allocated
            if loaded:
                torch.cuda.synchronize()
                self.rebuild_ms = (perf_counter() - started) * 1000
                self.rebuilt_bytes = loaded

    def _load(self, key):
        tensor = self.materialize(key)
        if (
            tensor.device.type != "cuda"
            or tensor.untyped_storage().nbytes() != self.sizes[key]
        ):
            raise ValueError(
                f"expected {self.sizes[key]} bytes of CUDA storage for {key}"
            )
        return tensor

    def _retain(self, key):
        tensor = self._load(key)
        if not self.storage.retain("cuda", key, {"weight": tensor}):
            raise ValueError(f"checkpoint weight exceeds remaining budget: {key}")

    def __iter__(self):
        return iter(self.sizes)

    def __len__(self):
        return len(self.sizes)

    def __contains__(self, key):
        return key in self.sizes

    def __getitem__(self, key):
        if key not in self.sizes:
            raise KeyError(key)
        entry = self.storage.get("cuda", key)
        if entry is not None:
            return entry["weight"]
        self.renewal.record_miss("cuda", key)
        return self._load(key)

    def begin_step(self):
        self.renewal.step_misses.clear()

    def trim_memory(self, domain, mib, keep_page_quota=False):
        if domain != self.domain or mib <= 0:
            raise ValueError("weight release unavailable for this domain")
        before = self.renewal.sizes_before_trim()
        self.allocation_generation += 1
        report = trim_weights(self.storage, mib, self.pinned)
        self.renewal.record_release(before, report)
        report.update(self.reclaim_report())
        return report

    def renew_resident(self, domain, name, mib):
        if domain != self.domain or not name.startswith("weight/"):
            return False
        allocated = self.storage.bytes_by_device["cuda"]
        started = perf_counter()
        self.allocation_generation += 1
        if not self.renewal.renew(name.removeprefix("weight/"), mib, self.materialize):
            return False
        # Renewal synchronizes before publishing. Include a successful live reconstruction
        # in the same byte-weighted estimate without adding fences to ordinary lookups.
        self.rebuild_ms += (perf_counter() - started) * 1000
        self.rebuilt_bytes += self.storage.bytes_by_device["cuda"] - allocated
        return True

    def resident_pool_bytes(self):
        allocated = self.storage.bytes_by_device["cuda"]
        quota, restored = self.renewal.pool_bytes() or (0, 0)
        return {
            self.domain: dict(
                quota=allocated + quota - restored,
                allocated=allocated,
                revocable_mib=0,
                allocation_generation=self.allocation_generation,
            )
        }

    def reclaim_report(self):
        reclaimable = self.storage.reclaimable("cuda", self.pinned)
        result = dict(reclaimable_mib={self.domain: reclaimable // MIB})
        if self.rebuilt_bytes and reclaimable >= MIB:
            result["reclaim_reload_ms_per_mib"] = {
                self.domain: self.rebuild_ms * MIB / self.rebuilt_bytes
            }
        return result

    def resident_demand(self):
        result = self.reclaim_report()
        if demand := self.renewal.demand():
            result["optional_resident_object"] = dict(domain=self.domain, **demand)
        return result
