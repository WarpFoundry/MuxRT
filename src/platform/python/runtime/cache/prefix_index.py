"""Prefix index over shared pages: sessions borrow the index's page tables instead of copying.

A radix trie per namespace, ``(variant, state_format)``, so prefixes never cross model
variants or state layouts. Each entry owns a forked ``PageTable`` plus optional
package-defined state (for example a recurrent snapshot at that length). A hit hands the
session a fork of the entry's table: sealed pages are shared by reference, and a partial
tail page is shared too, so the session's next append copies it (copy-on-write) instead of
writing into storage another owner still reads.

Entries without extra state can also serve a shorter match: their table is cut to the
matched length, which leaves a shared partial tail that the next append copies as well.
Entries with state serve only their exact length, since the state cannot be cut.

Dropping an entry drops the index's references; pages no session holds retire to the pool.
``attach`` installs the least-recently-used eviction as the pool's ``evict_prefix`` hook, so
an exhausted pool sheds prefixes before it fails. The host tier stays with
``runtime.prefix_cache``. This module must not import a device library.
"""
from dataclasses import dataclass, field

from .page_table import PageTable

RECEIPT_FIELDS = ("lookups", "hits", "prefix_hit_tokens", "hit_pages", "cow_pages",
                  "entries", "shared_pages", "evictions")


class _Node:
    __slots__ = ("edge", "children", "parent", "entry")

    def __init__(self, edge=(), parent=None):
        self.edge = edge
        self.children = {}
        self.parent = parent
        self.entry = None


@dataclass
class _Entry:
    table: PageTable
    state: object
    used: int


@dataclass
class PrefixHit:
    """A restored prefix: the session owns ``table`` (a fork) and continues at ``tokens``."""

    tokens: int
    table: PageTable
    state: object = None
    hit_pages: int = 0
    cow_pages: int = 0
    receipt: dict = field(default_factory=dict)


def _common(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _cut(table, length):
    """``table`` restricted to its first ``length`` tokens, sharing the same pages."""
    if length == table.length:
        return table.fork()
    width = table.pages[0].pool.width
    return PageTable(table.pages[:-(-length // width)], length)


class SharedPrefixIndex:
    def __init__(self, pool=None):
        self.roots = {}
        self.clock = 0
        self.stats = dict.fromkeys(("lookups", "hits", "prefix_hit_tokens", "hit_pages",
                                    "cow_pages", "evictions"), 0)
        if pool is not None:
            self.attach(pool)

    def attach(self, pool):
        pool.evict_prefix = self.evict_one

    def _tick(self):
        self.clock += 1
        return self.clock

    @staticmethod
    def namespace(variant, state_format):
        if not variant or not state_format:
            raise ValueError("prefix namespace needs a model variant and a state format")
        return (str(variant), str(state_format))

    def insert(self, namespace, tokens, table, state=None):
        """Keep ``table`` (and ``state``) for ``tokens``; the index holds its own fork."""
        tokens = tuple(tokens)
        if not tokens:
            raise ValueError("cannot index an empty prefix")
        if table.length != len(tokens):
            raise ValueError(f"page table holds {table.length} tokens, prefix has {len(tokens)}")
        node = self.roots.setdefault(namespace, _Node())
        rest = tokens
        while rest:
            child = node.children.get(rest[0])
            if child is None:
                child = _Node(rest, node)
                node.children[rest[0]] = child
                node, rest = child, ()
                break
            n = _common(child.edge, rest)
            if n < len(child.edge):
                mid = _Node(child.edge[:n], node)
                node.children[rest[0]] = mid
                child.edge = child.edge[n:]
                child.parent = mid
                mid.children[child.edge[0]] = child
                child = mid
            node, rest = child, rest[n:]
        node.entry = _Entry(table.fork(), state, self._tick())
        return node

    def match(self, namespace, tokens, limit=None):
        """The longest usable prefix of ``tokens`` (at most ``limit``), or ``None``."""
        self.stats["lookups"] += 1
        root = self.roots.get(namespace)
        tokens = tuple(tokens)
        if limit is not None:
            tokens = tokens[:limit]
        if root is None or not tokens:
            return None
        node, depth, best = root, 0, None
        rest = tokens
        while rest:
            child = node.children.get(rest[0])
            if child is None:
                break
            n = _common(child.edge, rest)
            depth += n
            node, rest = child, rest[n:]
            if n < len(child.edge):
                break
            if node.entry is not None:
                best = (node, depth)
        reached = best[1] if best else 0
        if depth > reached:
            # A stateless entry at or below the matched point can be cut to the matched length.
            below = self._stateless_below(node)
            if below is not None:
                return self._hit(below, depth)
        if best is None:
            return None
        return self._hit(*best)

    def _stateless_below(self, node):
        stack = [node]
        while stack:
            node = stack.pop()
            if node.entry is not None and node.entry.state is None:
                return node
            stack.extend(node.children.values())
        return None

    def _hit(self, node, length):
        entry = node.entry
        entry.used = self._tick()
        table = _cut(entry.table, length)
        state = entry.state if length == entry.table.length else None
        tail = table.partial_tail
        cow = int(tail is not None and not table.can_extend_tail())
        hit_pages = len(table.pages)
        receipt = {"prefix_hit_tokens": length, "hit_pages": hit_pages, "cow_pages": cow}
        for key, value in receipt.items():
            self.stats[key] += value
        self.stats["hits"] += 1
        return PrefixHit(length, table, state, hit_pages, cow, receipt)

    def _entries(self):
        for root in self.roots.values():
            stack = [root]
            while stack:
                node = stack.pop()
                if node.entry is not None:
                    yield node
                stack.extend(node.children.values())

    def __len__(self):
        return sum(1 for _ in self._entries())

    def shared_pages(self):
        """Distinct physical pages the index keeps alive; a repeated prefix counts once."""
        return len({id(p) for node in self._entries() for p in node.entry.table.pages})

    def evict_one(self):
        """Drop the least recently used entry; ``False`` when the index is empty."""
        victim = min(self._entries(), key=lambda node: node.entry.used, default=None)
        if victim is None:
            return False
        self._remove(victim)
        self.stats["evictions"] += 1
        return True

    def clear(self, namespace=None):
        if namespace is None:
            self.roots.clear()
        else:
            self.roots.pop(namespace, None)

    def _remove(self, node):
        node.entry = None
        # Prune entry-less leaves and merge single-child chains so the trie stays compressed.
        while node.parent is not None and node.entry is None:
            parent = node.parent
            if not node.children:
                del parent.children[node.edge[0]]
            elif len(node.children) == 1:
                (child,) = node.children.values()
                child.edge = node.edge + child.edge
                child.parent = parent
                parent.children[child.edge[0]] = child
            else:
                break
            node = parent
        for key, root in list(self.roots.items()):
            if not root.children:
                del self.roots[key]

    def receipt(self):
        out = {key: self.stats.get(key, 0) for key in RECEIPT_FIELDS}
        out["entries"] = len(self)
        out["shared_pages"] = self.shared_pages()
        return out
