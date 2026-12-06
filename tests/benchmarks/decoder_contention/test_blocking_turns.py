import unittest

from tests.benchmarks.decoder_contention.coincident_report import blocking_turns


class BlockingTurns(unittest.TestCase):
    def test_partial_overlaps_and_same_role_peers(self):
        def turn(start, finish):
            return dict(phase="compute", dispatch_us=start, finish_us=finish,
                        worker_us=4.5, work=dict(unit="layers", count=1))

        waiting = dict(role="embedding", due_s=1, embedding_turns=[turn(12, 18)])
        run = dict(audio_chunks=[dict(due_s=1, turns=[turn(18, 25)])],
                   peers=[waiting, dict(role="embedding", due_s=0, embedding_turns=[turn(8, 15)]),
                          dict(role="generation", due_s=2, generation_turns=[turn(20, 30)])])
        rows = blocking_turns(run, waiting, 10, 20)
        self.assertEqual([(r["role"], r["overlap_us"], r["turn_us"]) for r in rows],
                         [("embedding", 5, 7), ("asr", 2, 7)])
        self.assertEqual(rows[0]["worker_step_us"], 4.5)

    def test_only_observed_acceptance_can_order_competing_dispatches(self):
        waiting = dict(role="decision", accepted_us=100)
        times = [(80, 102), (100, 103), (108, 125)]
        peers = [dict(role="embedding", due_s=2, embedding_turns=[
            dict(phase="encode", dispatch_us=start, finish_us=end)]) for start, end in times]
        run = dict(audio_chunks=[], peers=[waiting, *peers])
        def intervals():
            return blocking_turns(run, waiting, 100, 110)
        self.assertEqual([x["dispatch_minus_accept_us"] for x in intervals()], [-20, 0, 8])
        self.assertEqual([x["overlap_us"] for x in intervals()], [2, 3, 2])
        del waiting["accepted_us"]
        self.assertTrue(all("dispatch_minus_accept_us" not in x for x in intervals()))
