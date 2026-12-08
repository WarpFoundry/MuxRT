"""Speculation receipts, per-step budget grants and the confirmed-position cursor.

The split of work for speculative decoding:

* the scheduler grants each session a draft width per step from a shared token budget
  (``SpecBudget.grant``) and narrows or widens that session's width from its receipts;
* cache management holds the draft pages for the granted width; a grant whose pages do not
  fit shrinks to what fits, and a grant of width 0 means plain decoding for that step;
* the target model verifies and commits, and reports a ``SpecReceipt``: tokens proposed,
  tokens accepted, tokens committed and the confirmed position after the commit;
* the session advances only to the confirmed position (``ConfirmedCursor``);
* the draft plugin proposes at most the granted width.

Receipt field names match the speculation group of ``logits_diff.py metrics``. This module
must not import a device library or a plugin.
"""
from dataclasses import asdict, dataclass, field

RECEIPT_FIELDS = ("proposed", "accepted", "committed", "position")


@dataclass(frozen=True)
class SpecReceipt:
    """One verification: ``committed`` tokens were confirmed, ending at ``position``."""

    proposed: int
    accepted: int
    committed: int
    position: int

    def __post_init__(self):
        if min(self.proposed, self.accepted, self.committed, self.position) < 0:
            raise ValueError("speculation receipt counts must not be negative")
        if self.accepted > self.proposed:
            raise ValueError("cannot accept more tokens than were proposed")
        if self.committed > self.accepted + 1:
            raise ValueError("a verification commits at most the accepted tokens plus one")
        if self.committed > self.position:
            raise ValueError("committed tokens end past the confirmed position")

    def as_dict(self):
        return asdict(self)


def commit_receipt(position, proposed, emitted, accepted):
    """The receipt for a commit of ``emitted`` tokens after ``position`` confirmed tokens."""
    return SpecReceipt(proposed=len(proposed), accepted=accepted, committed=len(emitted),
                       position=position + len(emitted))


class ConfirmedCursor:
    """The session's confirmed position; it moves only by receipts that continue it."""

    def __init__(self, position=0):
        if position < 0:
            raise ValueError("confirmed position must not be negative")
        self.position = position

    def advance(self, receipt):
        if receipt.position - receipt.committed != self.position:
            raise ValueError(f"receipt continues position {receipt.position - receipt.committed}, "
                             f"session is confirmed at {self.position}")
        self.position = receipt.position
        return self.position


@dataclass
class SpecGrant:
    """A step's draft width and the pages cache management holds for it."""

    session: object
    width: int
    pages: list = field(default_factory=list)


@dataclass
class _Width:
    width: int
    streak: int = 0


class SpecBudget:
    """Grant draft widths from ``tokens_per_step`` and adjust each session from its receipts.

    A session starts at ``max_width``. Two consecutive verifications that accept at most a
    quarter of a full-width proposal halve it (not below ``min_width``); two that accept all
    but at most one double it (not above ``max_width``). With ``pool``, each grant holds
    ``ceil(width / pool.width)`` draft pages of ``page_spec`` (``page_bytes`` each when newly
    allocated) until it is settled or dropped.
    """

    def __init__(self, tokens_per_step, max_width, min_width=1, pool=None, page_spec=None,
                 page_bytes=0):
        if tokens_per_step < 0 or not 1 <= min_width <= max_width:
            raise ValueError("speculation budget needs 1 <= min_width <= max_width and a "
                             "non-negative step budget")
        if pool is not None and page_bytes <= 0:
            raise ValueError("draft pages need a positive page size")
        self.tokens_per_step = tokens_per_step
        self.max_width, self.min_width = max_width, min_width
        self.pool, self.page_spec, self.page_bytes = pool, page_spec, page_bytes
        self.available = tokens_per_step
        self.widths = {}
        self.stats = dict.fromkeys(("grants", "fallbacks", "draft_pages", "proposed",
                                    "accepted", "committed"), 0)

    def begin_step(self):
        """Refill the shared budget at the start of a scheduler step."""
        self.available = self.tokens_per_step

    def width(self, session):
        return self.widths.setdefault(session, _Width(self.max_width)).width

    def grant(self, session, wanted):
        """At most ``wanted`` draft tokens for ``session`` this step; width 0 falls back."""
        width = max(0, min(wanted, self.width(session), self.available))
        pages = []
        if self.pool is not None and width:
            need = -(-width // self.pool.width)
            try:
                while len(pages) < need:
                    pages.append(self.pool.take(self.page_spec, self.page_bytes))
            except MemoryError:
                width = min(width, len(pages) * self.pool.width)
        self.available -= width
        self.stats["grants"] += 1
        self.stats["fallbacks"] += width == 0
        self.stats["draft_pages"] += len(pages)
        return SpecGrant(session, width, pages)

    def settle(self, grant, receipt):
        """Release the grant's pages, refund unused width and adjust the session's width."""
        if receipt.proposed > grant.width:
            raise ValueError(f"{receipt.proposed} tokens proposed under a grant of {grant.width}")
        grant.pages.clear()
        self.available += grant.width - receipt.proposed
        for key in ("proposed", "accepted", "committed"):
            self.stats[key] += getattr(receipt, key)
        state = self.widths.setdefault(grant.session, _Width(self.max_width))
        # Only full-width proposals say anything about the width; a capped tail does not.
        if receipt.proposed == 0 or receipt.proposed != state.width:
            return state.width
        if 4 * receipt.accepted <= receipt.proposed and state.width > self.min_width:
            state.streak = min(0, state.streak) - 1
            if state.streak == -2:
                state.width, state.streak = max(self.min_width, state.width // 2), 0
        elif receipt.accepted + 1 >= receipt.proposed and state.width < self.max_width:
            state.streak = max(0, state.streak) + 1
            if state.streak == 2:
                state.width, state.streak = min(self.max_width, state.width * 2), 0
        else:
            state.streak = 0
        return state.width

    def forget(self, session):
        self.widths.pop(session, None)

    def receipt(self):
        out = dict(self.stats)
        out["acceptance"] = out["accepted"] / out["proposed"] if out["proposed"] else None
        return out
