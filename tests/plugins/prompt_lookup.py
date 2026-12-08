"""Verify indexed proposals, crop, per-request ownership, EOS and greedy service semantics."""
import random
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.llm.decoding.prompt_lookup import Continuations, LookupDecoder


class Lookup(unittest.TestCase):
    def test_abi_import_uses_the_same_index_type(self):
        from runtime.continuations import Continuations as ABIIndex
        self.assertIs(ABIIndex, Continuations)

    def test_index_matches_first_valid_occurrence_after_each_append(self):
        rng = random.Random(321)
        history = []
        ix = Continuations(3)
        for _ in range(200):
            token = rng.randrange(5)
            history.append(token)
            ix.extend([token])
            possible = [history[i+n:i+n+4] for n in range(min(3,len(history)-1),0,-1)
                        for i in range(len(history)-n) if history[i:i+n]==history[-n:]]
            self.assertEqual(ix.propose(4,set()),next(iter(possible),[]))

    def test_minimum_match_rejects_shorter_suffix(self):
        index = Continuations(3, min_ngram=3)
        index.extend([1, 2, 3, 4, 2, 3])
        self.assertEqual(index.propose(4, set()), [])
        index.extend([1, 2, 3])
        self.assertEqual(index.propose(4, {2}), [4])

    def test_read_continuation_after_an_unverified_prefix(self):
        index = Continuations(3, min_ngram=3)
        index.extend([1, 2, 3, 7, 8, 9, 1, 2])
        self.assertEqual(index.propose(2, set(), after=[3]), [7, 8])
        self.assertEqual(index.propose(2, set()), [])
        self.assertEqual(index.tokens, [1, 2, 3, 7, 8, 9, 1, 2])

    def test_greedy_rollback_and_stop(self):
        class Verify:
            def __init__(self):
                self.ids=[]
            def verify(self,pending,proposals):
                self.ids.extend(pending)
                out=[(self.ids[-1]+1)%5]
                for token in proposals:
                    self.ids.append(token)
                    out.append((token+1)%5)
                return out
            def discard(self,n):
                if n: del self.ids[-n:]
        d=LookupDecoder(SimpleNamespace(open_lookup_verifier=Verify),{})
        state=d.open('spec-generate',dict(input_ids=[0,1,4,0,1],max_new_tokens=7,stop_ids=[0]))
        while 'output' not in (r:=d.step(state)):
            pass
        self.assertEqual(r['output']['token_ids'],[2,3,4,0])
        self.assertGreater(r['output']['proposed_tokens'],0)

    def test_package_formats_chat_and_owns_other_tasks(self):
        class Target:
            def prepare_lookup_request(self, task, data):
                if task == "chat":
                    return {"input_ids": [1, 2], "max_new_tokens": 1}, lambda result: {"text": str(result["token_ids"])}

            def open_lookup_verifier(self):
                return SimpleNamespace(verify=lambda pending, candidates: [7])

            def open(self, task, data):
                return task, data

        decoder = LookupDecoder(Target(), {})
        self.assertEqual(decoder.step(decoder.open("chat", {}))["output"], {"text": "[7]"})
        self.assertEqual(decoder.open("embedding", {"input": "text"}), ("embedding", {"input": "text"}))


if __name__=='__main__':
    unittest.main()
