import unittest

from check_page_steps import CASES, kernels


class PageStepTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(lengths=case, median_ms=dict(baseline=2., candidate=1.),
                          samples_ms=dict(baseline=[2.]*12, candidate=[1.]*12)) for case in CASES]

    def test_times(self):
        self.assertEqual(kernels(self.rows), [50.]*len(CASES))

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            kernels(self.rows[:-1])

    def test_short_sample(self):
        self.rows[0]["samples_ms"]["baseline"].pop()
        with self.assertRaisesRegex(ValueError, "invalid graph"):
            kernels(self.rows)

    def test_broken_median(self):
        self.rows[-1]["median_ms"]["candidate"] = 0.5
        with self.assertRaisesRegex(ValueError, "median"):
            kernels(self.rows)
