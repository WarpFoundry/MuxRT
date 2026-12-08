import gzip
import json
from pathlib import Path
import unittest

from .coincident_report import compare

from replays.benchmarks.decoder_contention.historical_rates import workload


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

    def test_reject_changed_model_outputs_before_comparing_rates(self):
        archive = Path(__file__).resolve().parents[2] / "evidence/stage-composition/plugin-boundaries/ready-routes/mixed.json.gz"
        with gzip.open(archive, "rt") as stream:
            reference = json.load(stream)["qualified-a"]
        embeddings = reference["embedding_control"]
        for reason, change in (
            ("transcript", dict(transcript="")),
            ("embedding metadata", dict(embedding_control=dict(embeddings, usage={}))),
            ("non-finite embedding", dict(embedding_control=dict(embeddings, vectors=[
                [float("nan"), *embeddings["vectors"][0][1:]], *embeddings["vectors"][1:]]))),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(AssertionError, reason):
                compare({"candidate": [dict(reference, **change)]}, reference)
