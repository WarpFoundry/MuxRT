import unittest

from replays.benchmarks.decoder_contention.coincident_report import blocking_turns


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

    def test_first_turn_compares_observed_arrivals_only(self):
        waiting = dict(accepted_us=100)
        peer = dict(role="embedding", due_s=2, first_dispatch_us=104,
                    embedding_turns=[dict(phase="start", dispatch_us=104, finish_us=108),
                                     dict(phase="end", dispatch_us=110, finish_us=115)])
        run = dict(audio_chunks=[], peers=[waiting, peer])
        for accepted in (97, 100, 102):
            peer["accepted_us"] = accepted
            first, resumed = blocking_turns(run, waiting, 100, 120)
            self.assertEqual(first["owner_accept_minus_waiter_us"], accepted - 100)
            self.assertNotIn("owner_accept_minus_waiter_us", resumed)
        del peer["accepted_us"]
        first, _ = blocking_turns(run, waiting, 100, 120)
        self.assertNotIn("owner_accept_minus_waiter_us", first)

    def test_serial_queue_order_keeps_gaps_and_ties_separate(self):
        from replays.benchmarks.decoder_contention.queue_order import report

        waiting = dict(role="decision", due_s=0, completed_s=.01, accepted_us=10, first_dispatch_us=20)
        peers = [waiting, dict(role="generation", due_s=0, generation_turns=[
            dict(phase="start", dispatch_us=6, finish_us=13),
            dict(phase="end", dispatch_us=16, finish_us=23)])]
        run = dict(audio_chunks=[], peers=peers)
        observation, = report([run], "decision")["requests"]
        self.assertEqual(observation["overlap_us"], {"in_flight": 3, "later_dispatch": 4})
        self.assertEqual(observation["unattributed_us"], 3)
        waiting["accepted_us"] = 16
        observation, = report([run], "decision")["requests"]
        self.assertEqual(observation["overlap_us"], {"same_microsecond": 4})
        del waiting["accepted_us"]
        with self.assertRaisesRegex(ValueError, "observed acceptance"):
            report([run], "decision")


class PairedArrivals(unittest.TestCase):
    def test_acceptance_and_dispatch_order_use_the_service_clock(self):
        from replays.benchmarks.decoder_contention.queue_order import paired_arrivals
        roles = ("embedding", "decision")
        peers = [dict(role=role, due_s=1, accepted_us=accepted, first_dispatch_us=dispatched)
                 for role, accepted, dispatched in zip(roles, (4, 6), (12, 8))]
        run = dict(peer_arrivals="coincident", peers=peers, audio_chunks=[dict(due_s=1)])
        row, = paired_arrivals([run], roles)
        self.assertEqual((row["both_waiting_us"], row["accepted_first"], row["dispatched_first"]),
                         (2, "embedding", "decision"))
        peers[0]["first_dispatch_us"] = 5
        self.assertEqual(paired_arrivals([run], roles)[0]["both_waiting_us"], -1)
        peers[0]["first_dispatch_us"] = 6
        self.assertEqual(paired_arrivals([run], roles)[0]["both_waiting_us"], 0)
        peers.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            paired_arrivals([run], roles)
