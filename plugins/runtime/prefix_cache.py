"""Bounded compressed token trie of immutable execution snapshots, private to one instance."""
from collections import Counter, OrderedDict

from runtime.placement import storages


class Node:
    def __init__(self, edge, parent=None):
        self.edge = edge
        self.parent = parent
        self.children = {}
        self.state = None
        self.allocations = None


class PrefixCache:
    def __init__(self, budget):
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

    def lookup(self, tokens, limit):
        node = self.root
        at = 0
        hit = None
        while at < limit:
            node = node.children.get(tokens[at])
            if node is None or at + len(node.edge) > limit:
                break
            end = at + len(node.edge)
            if tuple(tokens[at:end]) != node.edge:
                break
            at = end
            if node.state is not None:
                hit = node
        if hit is not None:
            self.lru.move_to_end(hit)
            return hit.state
        return None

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
        owned = storages(tensors)
        pool_blocks = storages(pooled)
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
        node.state = state
        node.allocations = allocations
        self.used += extra
        # A second view of a pooled allocation still belongs to the physical page pool.
        for key in pool_blocks.keys() & self.owned.keys():
            self.owned_by_device[key[0]] -= self.owned.pop(key)
        for key in owned.keys() - pool_blocks.keys() - self.references.keys():
            self.owned[key] = owned[key]
            self.owned_by_device[key[0]] += owned[key]
        self.references.update(allocations.keys())
        self.lru[node] = None
        while self.used > self.budget:
            self.evict_one()
        return wanted

    def evict_one(self):
        if not self.lru:
            return False
        node, _ = self.lru.popitem(last=False)
        for key, size in node.allocations.items():
            self.references[key] -= 1
            if not self.references[key]:
                self.used -= size
                if key in self.owned:
                    self.owned_by_device[key[0]] -= self.owned.pop(key)
                del self.references[key]
        node.state = node.allocations = None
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
        self.evictions += 1
        return True
