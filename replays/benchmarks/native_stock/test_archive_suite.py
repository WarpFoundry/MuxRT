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
    def test_bound_archive_recomputed_from_raw_records(self):
        from check_archive import audit, read
        root = Path(__file__).resolve().parents[2]/"evidence/graph-checkpoint/release-parity/bound"
        actual = audit(root)
        self.assertEqual(actual, read(root/"resident.json"))
        self.assertTrue(all(row["bound"] for row in actual["resident"].values()))

    def test_sealed_and_dynamic_pool_evidence(self):
        from check_archive import audit, read
        root = Path(__file__).resolve().parents[2]/"evidence/graph-checkpoint/release-parity/pool"
        report = audit(root)
        self.assertEqual(report, read(root/"resident.json"))
        self.assertTrue(all(row["passed"] for row in report["resident"].values()))
        panels = read(root/"media.json")["panels"]
        policies = {}
        for panel in panels:
            for name, data in panel["allocations"].items():
                sealed = data["receipt"]["sealed"]
                self.assertEqual(policies.setdefault(name, sealed), sealed)
        self.assertEqual(sum(policies.values()), 2)
        self.assertEqual(len(policies), 4)

    def test_media_audit_replays_live_checks(self):
        from check_archive import audit, read
        from media_checks import check_files, check_images, check_panels
        evidence = Path(__file__).resolve().parents[2]/"evidence"
        root = evidence/"graph-checkpoint/release-parity/installed"
        report = audit(root)
        self.assertFalse(any(row["passed"] for row in report["resident"].values()))
        media = read(root/"media.json")
        media["files"]["framed"][0]["truncated"] = True
        with self.assertRaises(ValueError):
            check_files(media["files"])
        cases = read(evidence/"sd15/fixtures.json")["cases"]
        images = media["images"]
        for bad in (dict(ssim=.84), dict(psnr_db=float("nan")), dict(phases=[]), dict(prompt="other")):
            with self.assertRaises(ValueError):
                check_images([dict(images[0], **bad), *images[1:]], cases)
        panels = media["panels"]
        with self.assertRaises(ValueError):
            check_panels(panels, "unrelated")
        panels[1]["outputs"]["omni"]["text"] = "blue"
        with self.assertRaises(ValueError):
            check_panels(panels, images[0]["rgb_sha256"])

    def test_fixed_pool_accounting(self):
        from media_checks import check_allocations
        receipt = dict(sealed=True, used_bytes=100, high_water_bytes=100,
                       pool_limit_bytes=256, backed_bytes=256, driver_mib=1, peak_mib=3)
        row = dict(receipt=receipt, reserved_mib=3, unbacked_mib=2)
        check_allocations(["test"], {"test": row})
        for bad in (dict(unbacked_mib=0), dict(reserved_mib=1),
                    dict(receipt=dict(receipt, used_bytes=257)),
                    dict(receipt=dict(receipt, driver_mib=True)),
                    dict(receipt=dict(receipt, pool_limit_bytes=128)),
                    dict(receipt=dict(receipt, backed_bytes=128))):
            with self.assertRaises(ValueError):
                check_allocations(["test"], {"test": dict(row, **bad)})
        with self.assertRaises(ValueError):
            check_allocations(["test"], {})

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

    def test_binding_requires_one_archive_and_one_series(self):
        import json
        from hashlib import sha256
        from check_archive import bound_series
        media = dict(workers=dict(asr="speech", text="decoder"), host_sha256="host",
                     text_files={"weights": "digest"}, text_revision="checkpoint")
        env = dict(series="first", plugin_sha256="decoder", files=media["text_files"],
                   revision="checkpoint", sdk_entry="stream", sdk_sha256="host")

        def check(task="text", rows=None, **changes):
            raw = json.dumps(dict(env, **changes)).encode()
            if rows is None:
                rows = [dict(environment_sha256=sha256(raw).hexdigest()) for _ in range(10)]
            return bound_series(task, media, raw, rows)

        self.assertTrue(check())
        self.assertTrue(check("asr", plugin_sha256="speech"))
        for change in (dict(plugin_sha256="other"), dict(series=""), dict(sdk_sha256="old"),
                       dict(files={"weights": "other"}), dict(revision="old")):
            with self.assertRaises(ValueError):
                check(**change)
        rows = [dict(environment_sha256=sha256(json.dumps(env).encode()).hexdigest()) for _ in range(10)]
        with self.assertRaises(ValueError):
            check(rows=rows, series="next")
        rows[-1].clear()
        with self.assertRaises(ValueError):
            check(rows=rows)
        self.assertFalse(bound_series("text", {}, b"{}", [{}]))

    def test_existing_results_not_reused(self):
        from paired import run_pair_series
        with tempfile.TemporaryDirectory() as tmp, patch("paired.Monitor") as monitor:
            monitor.return_value.identity.return_value = dict(gpu="gpu")
            root = Path(tmp)
            for name in ("environment.json", "1-native.json", "summary.json"):
                path = root/name
                path.write_text("old")
                with self.assertRaises(FileExistsError):
                    run_pair_series("ref", root, None, {})
                self.assertEqual(path.read_text(), "old")
                path.unlink()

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
