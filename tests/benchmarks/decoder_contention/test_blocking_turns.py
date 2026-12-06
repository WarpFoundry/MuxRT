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
