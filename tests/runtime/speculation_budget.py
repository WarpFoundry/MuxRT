"""Speculation receipts, confirmed positions, per-step grants and draft-page holds."""
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.speculation import ConfirmedCursor, SpecBudget, SpecReceipt, commit_receipt
from runtime.cache.pool import PagePool
from runtime.speculation_budget import RECEIPT_FIELDS


class Allocator:
    def alloc(self, spec):
        return bytearray(1)

    def free(self, buffer):
        pass

    def nbytes(self, buffer):
        return 1

    def fits(self, buffer, spec):
        return True

    def event_wait(self, events, buffer):
        return None

    def event_done(self, event):
        return True


class Receipts(unittest.TestCase):
    def test_receipt_checks_its_counts(self):
        receipt = commit_receipt(5, [1, 2, 3], [1, 2, 9], 2)
        self.assertEqual(receipt.as_dict(), dict(proposed=3, accepted=2, committed=3, position=8))
        self.assertEqual(tuple(receipt.as_dict()), RECEIPT_FIELDS)
        for bad in [(2, 3, 1, 1), (2, 1, 3, 3), (2, 2, 3, 2), (-1, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                SpecReceipt(*bad)

    def test_cursor_moves_only_by_continuing_receipts(self):
        cursor = ConfirmedCursor()
        self.assertEqual(cursor.advance(commit_receipt(0, [4, 5], [4, 6], 1)), 2)
        with self.assertRaises(ValueError):
            cursor.advance(commit_receipt(0, [7], [7], 1))
        self.assertEqual(cursor.position, 2)


class Budget(unittest.TestCase):
    def test_step_budget_is_shared_and_refunded(self):
        budget = SpecBudget(tokens_per_step=6, max_width=4)
        a, b = budget.grant("a", 4), budget.grant("b", 4)
        self.assertEqual((a.width, b.width), (4, 2))
        self.assertEqual(budget.grant("c", 4).width, 0)
        budget.settle(a, SpecReceipt(1, 1, 2, 2))
        self.assertEqual(budget.available, 3)
        budget.begin_step()
        self.assertEqual(budget.available, 6)
        with self.assertRaises(ValueError):
            budget.settle(b, SpecReceipt(3, 0, 1, 1))
        out = budget.receipt()
        self.assertEqual((out["grants"], out["fallbacks"], out["proposed"]), (3, 1, 1))
        self.assertEqual(out["acceptance"], 1.0)

    def test_width_narrows_on_rejection_and_widens_on_acceptance(self):
        budget = SpecBudget(tokens_per_step=100, max_width=8, min_width=2)
        position, widths = 0, []
        for accepted_all in [False] * 6 + [True] * 6:
            budget.begin_step()
            grant = budget.grant("s", 8)
            accepted = grant.width if accepted_all else 0
            receipt = commit_receipt(position, [0] * grant.width, [0] * (accepted + 1), accepted)
            position = receipt.position
            widths.append(budget.settle(grant, receipt))
        self.assertEqual(widths, [8, 4, 4, 2, 2, 2, 2, 4, 4, 8, 8, 8])
        # A capped proposal shorter than the width does not move it.
        grant = budget.grant("s", 3)
        self.assertEqual(budget.settle(grant, SpecReceipt(3, 0, 1, 1)), 8)
        budget.forget("s")
        self.assertEqual(budget.width("s"), 8)

    def test_draft_pages_are_held_until_settled_and_shrink_the_grant(self):
        pool = PagePool(8, 3, Allocator())
        budget = SpecBudget(tokens_per_step=64, max_width=32, pool=pool, page_spec="draft",
                            page_bytes=1)
        grant = budget.grant("s", 32)
        self.assertEqual((grant.width, len(grant.pages)), (24, 3))
        self.assertEqual(budget.grant("t", 8).width, 0)
        budget.settle(grant, SpecReceipt(24, 24, 25, 25))
        self.assertEqual(len(pool.retired), 3)
        again = budget.grant("t", 8)
        self.assertEqual((again.width, pool.reuses), (8, 1))
        self.assertEqual(budget.receipt()["draft_pages"], 4)


class Layering(unittest.TestCase):
    def test_module_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None\n"
                "import plugin_sdk.speculation, runtime.speculation_budget")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": str(_REPO / "src/platform/python")})


if __name__ == "__main__":
    unittest.main()
