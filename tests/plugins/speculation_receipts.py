"""Linear speculation reports per-verification receipts and only advances to confirmed positions."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.speculation import SpecReceipt
from plugins.llm.decoding.linear import LinearDecoder
from plugins.llm.decoding.prompt_lookup import LookupDecoder


class Clock:
    """Seconds that pass only inside verification: 10 ms plus 1 ms per proposal."""
    now = 0.0

    @classmethod
    def read(cls):
        return cls.now


class Count:
    """Target that always continues with the previous token plus one (mod 50)."""

    def __init__(self):
        self.ids = []

    def verify(self, pending, proposals):
        Clock.now += (10 + len(proposals)) / 1e3
        self.ids.extend(pending)
        out = [(self.ids[-1] + 1) % 50]
        for token in proposals:
            self.ids.append(token)
            out.append((token + 1) % 50)
        return out

    def discard(self, n):
        if n:
            del self.ids[-n:]


class Proposer:
    """Proposes the target's continuation when ``good``, otherwise a token it never picks."""

    def __init__(self, good):
        self.good, self.tokens, self.widths = good, [], []

    def extend(self, tokens):
        self.tokens.extend(tokens)

    def propose(self, n, stops):
        self.widths.append(n)
        last = self.tokens[-1]
        return [(last + i + 1) % 50 for i in range(n)] if self.good else [99] * n


class Decoder(LinearDecoder):
    def __init__(self, options, good=True):
        super().__init__(SimpleNamespace(), options, Count)
        self.good, self.proposers, self.clock = good, [], Clock.read

    def new_proposer(self):
        self.proposers.append(Proposer(self.good))
        return self.proposers[-1]

    def probe(self, config):
        return None


def run(decoder, payload):
    state = decoder.open('spec-generate', payload)
    while 'output' not in (reply := decoder.step(state)):
        pass
    return state, reply['output']


class Receipts(unittest.TestCase):
    def check_receipts(self, state, output):
        receipts = state.receipts
        self.assertTrue(all(isinstance(r, SpecReceipt) for r in receipts))
        self.assertEqual(sum(r.proposed for r in receipts), output['proposed_tokens'])
        self.assertEqual(sum(r.accepted for r in receipts), output['accepted_tokens'])
        self.assertEqual(sum(r.committed for r in receipts), len(output['token_ids']))
        self.assertEqual(state.cursor.position, len(output['token_ids']))
        positions = [r.position for r in receipts]
        self.assertEqual(positions, sorted(positions))

    def test_lookup_receipts_add_up_to_the_output(self):
        decoder = LookupDecoder(SimpleNamespace(open_lookup_verifier=Count), {})
        payload = dict(input_ids=[0, 1, 2, 3, 0, 1], max_new_tokens=9)
        state, output = run(decoder, payload)
        self.assertEqual(output['token_ids'], [2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.check_receipts(state, output)
        self.assertIsNone(state.budget)

    def test_adaptive_width_keeps_the_output_and_narrows_on_rejection(self):
        payload = dict(input_ids=[3], max_new_tokens=24)
        plain_state, plain = run(Decoder({'draft_tokens': 8}, good=False), payload)
        decoder = Decoder({'draft_tokens': 8, 'adaptive_draft': True, 'min_draft_tokens': 2},
                          good=False)
        state, adaptive = run(decoder, payload)
        self.assertEqual(adaptive['token_ids'], plain['token_ids'])
        self.assertEqual(adaptive['token_ids'], list(range(4, 28)))
        self.check_receipts(plain_state, plain)
        self.check_receipts(state, adaptive)
        self.assertEqual(decoder.proposers[0].widths[:6], [8, 8, 4, 4, 2, 2])
        self.assertLess(adaptive['proposed_tokens'], plain['proposed_tokens'])
        self.assertEqual(decoder.budget.receipt()['accepted'], 0)
        state.close()
        self.assertNotIn(state, decoder.budget.widths)

    def test_adaptive_width_stays_full_while_drafts_are_accepted(self):
        decoder = Decoder({'draft_tokens': 4, 'adaptive_draft': True})
        state, output = run(decoder, dict(input_ids=[5], max_new_tokens=16, stop_ids=[15]))
        self.assertEqual(output['token_ids'], list(range(6, 16)))
        self.assertEqual(set(decoder.proposers[0].widths), {4})
        self.check_receipts(state, output)
        self.assertEqual(decoder.budget.receipt()['acceptance'], 1.0)

    def test_cost_control_stops_drafting_when_drafts_are_rejected(self):
        payload = dict(input_ids=[3], max_new_tokens=40)
        decoder = Decoder({'draft_tokens': 4, 'draft_control': 'cost', 'probe_every': 1000}, good=False)
        state, output = run(decoder, payload)
        self.assertEqual(output['token_ids'], list(range(4, 44)))
        self.check_receipts(state, output)
        widths = decoder.proposers[0].widths
        self.assertEqual(widths[0], 4)  # the prefill step is not controlled
        self.assertEqual(widths[-10:], [0] * 10)
        self.assertLess(output['draft_control']['acceptance']['draft'][0], 0.6)

    def test_cost_control_keeps_full_width_when_drafts_are_accepted(self):
        decoder = Decoder({'draft_tokens': 4, 'draft_control': 'cost', 'probe_every': 1000})
        state, output = run(decoder, dict(input_ids=[5], max_new_tokens=40))
        self.assertEqual(output['token_ids'], [(5 + i) % 50 for i in range(1, 41)])
        self.check_receipts(state, output)
        self.assertEqual(decoder.proposers[0].widths[-3:], [4, 4, 4])

    def test_cost_control_on_lookup_caps_width_by_the_match(self):
        decoder = LookupDecoder(SimpleNamespace(open_lookup_verifier=Count), {'draft_control': 'cost'})
        state, output = run(decoder, dict(input_ids=[0, 1, 2, 3, 0, 1], max_new_tokens=9))
        self.assertEqual(output['token_ids'], [2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.check_receipts(state, output)
        self.assertIn('lookup', output['draft_control']['acceptance'])

    def test_cost_control_and_adaptive_width_are_exclusive(self):
        with self.assertRaises(ValueError):
            Decoder({'draft_control': 'cost', 'adaptive_draft': True})
        with self.assertRaises(ValueError):
            Decoder({'draft_control': 'fast'})

    def test_receipt_rejects_a_commit_past_the_acceptance(self):
        with self.assertRaises(ValueError):
            SpecReceipt(proposed=2, accepted=0, committed=2, position=2)


if __name__ == "__main__":
    unittest.main()
