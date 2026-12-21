from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from archive_suite import bind, checksum, run


class ArchiveSuiteTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.archive = self.root/"muxrt-test-linux-x86_64.tar.gz"
        self.archive.write_bytes(b"fixture")
        self.graph = dict(version="test", archives={self.archive.name: checksum(self.archive)})

    def test_same_archive(self):
        self.assertEqual(bind(self.archive, self.graph), "test")
        with self.assertRaisesRegex(ValueError, "archive"):
            bind(self.archive, dict(self.graph, version="other"))
        self.archive.write_bytes(b"different build")
        with self.assertRaisesRegex(ValueError, "archive"):
            bind(self.archive, self.graph)

    def test_refuse_short_clip_before_import(self):
        with self.assertRaisesRegex(ValueError, "speech"):
            run(self.archive, self.graph, self.root, self.archive, self.root)

    def test_clean_failed_deployment(self):
        import tarfile
        with patch("archive_suite.JFK", checksum(self.archive)), patch("tempfile.tempdir", str(self.root)):
            with self.assertRaises(tarfile.ReadError):
                run(self.archive, self.graph, self.root, self.archive, self.root)
        self.assertEqual(list(self.root.iterdir()), [self.archive])


class ResidentParityTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(engine=name, pair=i+1, position=j+1, resident_s=[1, 1, 2],
                          median_s=999, cold_s=1, peak_mib=200)
                     for i in range(5)
                     for j, name in enumerate(("native", "ref")[::-1 if i%2 else 1])]

    def test_ties_and_regressions(self):
        from paired import summarize
        result = summarize("ref", self.rows)
        self.assertTrue(all(result["parity"].values()))
        self.assertEqual(result["native"]["median_s"], 1)
        for row in self.rows:
            if row["engine"] == "native":
                row.update(resident_s=[.9]*3, peak_mib=201)
        self.assertEqual(summarize("ref", self.rows)["parity"],
                         dict(resident=True, throughput=True, peak_mib=False))

    def test_missing_and_invalid_records(self):
        from paired import summarize
        with self.assertRaises(ValueError):
            summarize("ref", self.rows[:-1])
        for bad in (dict(position=2), dict(resident_s=[1]), dict(peak_mib=float("nan"))):
            with self.assertRaises(ValueError):
                summarize("ref", [dict(self.rows[0], **bad), *self.rows[1:]])


class OfflineAuditTest(unittest.TestCase):
    def test_recompute_quality(self):
        from check_archive import quality, QUESTIONS, TEXT
        panel = [dict(question=q, expected=a, answer=a) for q, a in QUESTIONS]
        row = dict(quality=panel, units=128, ids=[1]*128)
        self.assertTrue(quality("vllm", [row])["passed"])
        panel[0].update(answer="incorrect", match=True)
        self.assertFalse(quality("vllm", [row])["passed"])
        with self.assertRaises(ValueError):
            quality("vllm", [dict(row, units=127)])
        audio = [dict(engine=name, units=11, text=TEXT) for name in ("native", "faster-whisper")]
        self.assertTrue(quality("faster-whisper", audio)["passed"])
        audio[0].update(text=TEXT.split(" ", 1)[1], wer=0)
        self.assertFalse(quality("faster-whisper", audio)["passed"])

    def test_failed_series_removes_warm_cache(self):
        from paired import run_pair_series
        paths = []

        def fail(*args):
            cache = Path(args[-1])
            paths.append(cache)
            (cache/"weights").write_text("partial")
            raise RuntimeError("interrupted")

        with patch("paired._run_pairs", side_effect=fail), self.assertRaises(RuntimeError):
            run_pair_series("ref", None, None, None)
        self.assertFalse(paths[0].exists())
