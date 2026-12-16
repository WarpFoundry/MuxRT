import unittest

from pathlib import Path
from unittest.mock import patch

from check_bf16_release import check_release, qualify, retain_answers


def sample():
    return [dict(model="a", reference=ref, order=order, version="1", device="gpu",
                 worker="w", schedule="s", gains=[12,18,14], correct=[1,1], peaks=[128,96], lost=[],
                 required_ids=["a"], solved_ids=["a"], native_tokens=[[5, 3], [1, 0]],
                 windows=[(10*i,10*i+2), (10*i+3,10*i+5)])
            for i,(ref,order) in enumerate((ref,order) for ref in ("sglang","vllm")
                                            for order in ("bf16","bf16-reverse"))]


class Release(unittest.TestCase):
    @patch("builtins.print")
    @patch("check_bf16_release.audit", side_effect=[True, False, True, True])
    @patch("check_bf16_release.compare")
    def test_previous_loss_cannot_be_erased(self, compare, audit, _):
        def pair(*args, **kwargs):
            ref = "sglang" if kwargs["sglang"] else "vllm"
            kwargs["observations"].extend(r for r in sample() if r["reference"] == ref)
            return True

        compare.side_effect = pair
        history = [("a", "sglang", "old", "10"), ("a", "vllm", "older", "11")]
        self.assertFalse(qualify(Path("."), [("a", "profile", "30", "20")], 12, history))
        self.assertEqual([(call.args[0], call.args[4]) for call in audit.call_args_list],
                         [(Path(deployment)/"a", ref) for ref in ("sglang", "vllm")
                          for deployment in ("sglang", "vllm")])

    @patch("builtins.print")
    def test_same_count_different_correct_answers(self, _):
        rows = sample()
        rows[-1].update(required_ids=["b"], solved_ids=["b"])
        self.assertFalse(retain_answers(rows))
        for row in rows:
            row["solved_ids"] = ["a", "b"]
        self.assertTrue(retain_answers(rows))
        self.assertTrue(retain_answers(rows + [dict(sample()[0], model="other")]))

    def test_cross_reference_overlap(self):
        rows = sample()
        rows[2]["windows"][0] = (14,17)
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_release(rows)

    def test_different_worker_or_input(self):
        for key in ("worker", "schedule", "device", "version"):
            rows = sample()
            rows[-1][key] = "other"
            with self.assertRaisesRegex(ValueError, "changed"):
                check_release(rows)

    def test_required_orders(self):
        rows = sample()
        with self.assertRaisesRegex(ValueError, "missing"):
            check_release(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_release(rows+rows[:1])

    def test_drift_is_reported_separately(self):
        rows = sample()
        self.assertEqual(check_release(rows), {"a":0})
        rows[-1]["native_tokens"][0][1] = 4
        self.assertEqual(check_release(rows), {"a":1})
