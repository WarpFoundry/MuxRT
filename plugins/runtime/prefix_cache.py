"""Bounded compressed token trie of immutable execution snapshots, private to one instance."""
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from time import perf_counter


@dataclass(frozen=True)
class PrefixMatch:
    matched_tokens: int
    restored_tokens: int
    state: object
    device_bytes: dict
    node: object = None

    def confirm_restore(self):
        if self.node is not None:
            self.node.restores += 1


class Node:
    def __init__(self, edge, parent=None):
        self.edge = edge
        self.parent = parent
        self.children = {}
        self.restores = 0
        self.state = None
        self.allocations = None
        self.device_bytes = None


class PrefixCache:
    def __init__(self, budget, on_evict=None, min_writeback_hits=0):
        self.min_writeback_hits = min_writeback_hits
        self.on_evict = on_evict
        self.budget = budget
        self.root = Node(())
        self.lru = OrderedDict()
        self.references = Counter()
        self.owned = {}
        self.owned_by_device = Counter()
        self.used = 0
        self.evictions = 0
        self.lent_mib = 0

    def revocable_mib(self):
        return (self.budget - self.used) // 1048576

    def lend(self, mib):
        if mib < 0:
            raise ValueError("prefix loan must be nonnegative")
        amount = min(self.revocable_mib(), mib)
        self.budget -= amount * 1048576
        self.lent_mib += amount
        return amount

    def repay(self, mib):
        if not 0 <= mib <= self.lent_mib:
            raise ValueError("prefix grant exceeds outstanding loan")
        self.lent_mib -= mib
        self.budget += mib * 1048576

    def match(self, tokens, restore_limit):
        """Measure the indexed path and select its deepest allowed complete snapshot."""
        node = self.root
        at = restored = 0
        hit = None
        while at < len(tokens):
            child = node.children.get(tokens[at])
            if child is None:
                break
            edge = child.edge
            end = at + len(edge)
            if end > len(tokens) or tuple(tokens[at:end]) != edge:
                for token in edge:
                    if at == len(tokens) or token != tokens[at]:
                        break
                    at += 1
                break
            node = child
            at = end
            if node.state is not None and at <= restore_limit:
                hit, restored = node, at
        if hit is None:
            return PrefixMatch(at, 0, None, {})
        self.lru.move_to_end(hit)
        return PrefixMatch(at, restored, hit.state, hit.device_bytes, hit)

    def lookup(self, tokens, limit):
        return self.match(tokens, limit).state

    def _insert(self, tokens):
        node = self.root
        at = 0
        while at < len(tokens):
            first = tokens[at]
            child = node.children.get(first)
            if child is None:
                leaf = Node(tokens[at:], node)
                node.children[first] = leaf
                return leaf
            edge = child.edge
            length = 1
            while length < len(edge) and at+length < len(tokens) and edge[length] == tokens[at+length]:
                length += 1
            if length == len(edge):
                node = child
            else:
                node = Node(edge[:length], node)
                node.parent.children[first] = node
                child.edge = edge[length:]
                child.parent = node
                node.children[child.edge[0]] = child
            at += length
        return node

    def remember(self, tokens, state, tensors, *, pooled=()):
        from runtime.placement import storages

        return self.remember_allocations(tokens, state, storages(tensors), storages(pooled))

    def remember_allocations(self, tokens, state, owned, pool_blocks):
        allocations = owned | pool_blocks
        extra = sum(size for key, size in allocations.items() if key not in self.references)
        shortage = max(0, self.used + extra - self.budget)
        # Request a loan repayment only if the candidate could fit at the restored ceiling.
        wanted = min(self.lent_mib, (shortage + 1048575) // 1048576)
        size = sum(allocations.values())
        if size > self.budget:
            return wanted if size <= self.budget + self.lent_mib * 1048576 else 0
        node = self._insert(tuple(tokens))
        if node.state is not None:
            self.lru.move_to_end(node)
            return 0
        node.restores = 0
        node.state = state
        node.allocations = allocations
        node.device_bytes = Counter()
        for (device, _), size in allocations.items():
            node.device_bytes[device] += size
        self.used += extra
        # A second view of a pooled allocation still belongs to the physical page pool.
        for key in pool_blocks.keys() & self.owned.keys():
            self.owned_by_device[key[0]] -= self.owned.pop(key)
        for key in owned.keys() - pool_blocks.keys() - self.references.keys():
            self.owned[key] = owned[key]
            self.owned_by_device[key[0]] += owned[key]
        self.references.update(allocations.keys())
        self.lru[node] = None
        try:
            while self.used > self.budget:
                self.evict_one()
        except Exception:
            # A failed transfer leaves its source intact. Drop the unpublished replacement.
            self._remove(node)
            raise
        return wanted

    def evict_one(self):
        if not self.lru:
            return False
        node = next(iter(self.lru))
        if self.on_evict and node.restores >= self.min_writeback_hits:
            edges = []
            branch = node
            while branch.parent is not None:
                edges.append(branch.edge)
                branch = branch.parent
            self.on_evict(tuple(token for edge in reversed(edges) for token in edge), node.state)
        self._remove(node)
        self.evictions += 1
        return True

    def _remove(self, node):
        del self.lru[node]
        for key, size in node.allocations.items():
            self.references[key] -= 1
            if not self.references[key]:
                self.used -= size
                if key in self.owned:
                    self.owned_by_device[key[0]] -= self.owned.pop(key)
                del self.references[key]
        node.state = node.allocations = node.device_bytes = None
        while node.parent is not None and node.state is None and len(node.children) < 2:
            parent = node.parent
            if node.children:
                child = next(iter(node.children.values()))
                child.edge = node.edge + child.edge
                child.parent = parent
                parent.children[node.edge[0]] = child
            else:
                del parent.children[node.edge[0]]
            node.children.clear()
            node.parent = None
            node = parent


class HostPrefixStore:
    """Private LRU of complete images, each owning its mapping until eviction.

    The codec copies into a private allocation and reports its physical identity.
    The worker serializes restores, eviction and quota changes at operation boundaries.
    """

    def __init__(self, budget, codec):
        self.index = PrefixCache(budget)
        self.codec = codec
        self.writes = 0
        self.written_bytes = 0
        self.write_ms = 0.
        self.desired_budget = 0

    def lend(self, mib):
        self.desired_budget = 0
        return self.index.lend(mib)

    def pool_resources(self):
        return {
            "quota": self.index.budget,
            "allocated": self.index.used,
            "revocable_mib": self.index.revocable_mib(),
            "allocation_generation": self.writes + self.index.evictions,
        }

    def growth_target(self):
        """Outstanding debt after granting enough space for the observed writeback."""
        shortage = max(0, self.desired_budget - self.index.budget)
        if shortage and self.index.lent_mib:
            return max(0, self.index.lent_mib - (shortage + 1048575) // 1048576)
        return None

    def save(self, tokens, state):
        if self.index.match(tokens, len(tokens)).restored_tokens == len(tokens):
            return
        layout = self.codec.layout(state)
        size = layout.allocation_bytes
        ceiling = self.index.budget + self.index.lent_mib * 1048576
        if size <= ceiling and self.index.lent_mib:
            self.desired_budget = min(ceiling, self.index.used + size)
        if not size or size > self.index.budget:
            return
        while self.index.used + size > self.index.budget:
            self.index.evict_one()
        start = perf_counter()
        image, owned = self.codec.to_host(state, layout)
        self.index.remember_allocations(tokens, (image, layout.payload_bytes), owned, {})
        self.writes += 1
        self.written_bytes += layout.payload_bytes
        self.write_ms += (perf_counter() - start) * 1000

    def trim(self, mib):
        """At a worker safe point, release whole private mappings in LRU order."""
        before = self.index.used
        entries = len(self.index.lru)
        while before - self.index.used < mib * 1048576 and self.index.evict_one():
            pass
        removed = before - self.index.used
        returned = self.lend(min(mib, removed // 1048576))
        return dict(
            released_mib=returned,
            cache_released_mib=returned,
            unmapped_bytes=removed,
            evicted_host_prefixes=entries - len(self.index.lru),
        )


class HostPrefixCache(HostPrefixStore):
    """Choose between device and host checkpoints using measured restoration costs."""

    def __init__(self, budget, codec):
        super().__init__(budget, codec)
        self.last_read = None

    def resolve(self, tokens, limit, device, prefill):
        info = {"source": "device" if device.state is not None else "miss", "restore_ms": 0.}
        if not self.index.lru:
            return device, info
        host = self.index.match(tokens, self.codec.restore_limit(limit))
        matched = max(device.matched_tokens, host.matched_tokens)
        saved = host.restored_tokens - device.restored_tokens
        if saved > 0:
            image, size = host.state
            if self.last_read and prefill:
                read_bytes, read_ms = self.last_read
                count, prefill_ms = prefill
                info["estimated_restore_ms"] = read_ms * size / read_bytes
                info["estimated_recompute_ms"] = prefill_ms * saved / count
                if info["estimated_restore_ms"] >= info["estimated_recompute_ms"]:
                    info["host_skipped"] = "recompute_cheaper"
                    return replace(device, matched_tokens=matched), info
            start = perf_counter()
            state = self.codec.from_host(image)
            elapsed = (perf_counter() - start) * 1000
            if size:
                self.last_read = size, elapsed
            info.update(source="host", restore_ms=elapsed, restored_bytes=size)
            return replace(host, state=state, matched_tokens=matched), info
        return replace(device, matched_tokens=matched), info
