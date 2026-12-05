import unittest

from tests.benchmarks.decoder_contention.historical_rates import workload


class WorkloadMatching(unittest.TestCase):
    def test_compares_peer_times_and_effective_cpu_placement(self):
        peer = dict(role="decision", due_s=2)
        run = dict(audio_chunks=[dict(due_s=2, audio_end_s=2)], peers=[peer], worker_cpus=[0, 1])
        roles = {k: [1, 0] for k in ("asr", "decision", "embedding", "generation")}
        alternative = dict(run, worker_cpus=None, role_cpus=roles)
        self.assertEqual(workload(run), workload(alternative))
        self.assertEqual(workload(run), workload(dict(run, journal_enabled=False)))
        self.assertNotEqual(workload(run), workload(dict(run, journal_enabled=True)))
        self.assertNotEqual(workload(run), workload(dict(alternative, role_cpus=dict(roles, decision=[0]))))
        self.assertNotEqual(workload(run), workload(dict(run, peers=[dict(peer, due_s=2.001)])))
        self.assertNotEqual(workload(run), workload(dict(run, peers=[peer, peer])))
