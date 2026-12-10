"""Cost-model choice of draft source and width, including no speculation."""
import random
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.speculation import PLAIN, SpecController


def run(controller, step_ms, accept, steps, available=None, seed=0):
    """Drive the controller against a synthetic device; return tokens per ms and choices."""
    rng = random.Random(seed)
    tokens = ms = 0.0
    chosen = {}
    for _ in range(steps):
        option = controller.choose(available)
        source, width = option
        accepted = 0
        while accepted < width and rng.random() < accept.get(source, 0):
            accepted += 1
        cost = step_ms(source, width)
        controller.observe(option, width, accepted, cost)
        tokens += accepted + 1
        ms += cost
        chosen[option] = chosen.get(option, 0) + 1
    return tokens / ms, chosen


class Choice(unittest.TestCase):
    def test_expected_tokens_follow_cumulative_acceptance(self):
        c = SpecController({"mtp": [0.5, 0.5]}, 2)
        self.assertAlmostEqual(c.expected_tokens("mtp", 2), 1 + 0.5 + 0.25)
        self.assertEqual(c.expected_tokens(None, 0), 1)

    def test_cheap_drafts_with_high_acceptance_use_full_width(self):
        c = SpecController({"mtp": 0.86}, 3)
        rate, chosen = run(c, lambda s, k: 10 + 1.5 * k, {"mtp": 0.86}, 400)
        self.assertEqual(max(chosen, key=chosen.get), ("mtp", 3))
        self.assertGreater(rate, 1 / 10)

    def test_poor_acceptance_falls_back_to_plain_decoding(self):
        c = SpecController({"lookup": 0.9}, 4)
        _, chosen = run(c, lambda s, k: 10 + 4 * k, {"lookup": 0.05}, 400)
        self.assertEqual(max(chosen, key=chosen.get), PLAIN)
        self.assertLess(c.accept["lookup"][0], 0.3)

    def test_width_tracks_the_cost_curve(self):
        # Width 1 is cheap; widths 2 and 3 pay a large step (e.g. a second kernel launch).
        cost = lambda s, k: 10 + (1 if k == 1 else 12 if k else 0)
        c = SpecController({"mtp": 0.8}, 3)
        _, chosen = run(c, cost, {"mtp": 0.8}, 400)
        self.assertEqual(max(chosen, key=chosen.get), ("mtp", 1))

    def test_sources_compete_and_availability_caps_width(self):
        c = SpecController({"mtp": 0.86, "lookup": 0.6}, {"mtp": 2, "lookup": 4})
        _, chosen = run(c, lambda s, k: 10 + (2 * k if s == "mtp" else 0.5 * k),
                        {"mtp": 0.7, "lookup": 0.95}, 400)
        self.assertEqual(max(chosen, key=chosen.get)[0], "lookup")
        self.assertEqual(c.options({"mtp": 9, "lookup": 1}), [PLAIN, ("mtp", 1), ("mtp", 2), ("lookup", 1)])
        self.assertEqual(c.options({"lookup": 1}), [PLAIN, ("lookup", 1)])
        self.assertEqual(c.choose({"mtp": 0, "lookup": 0}), PLAIN)

    def test_warmup_sample_is_dropped(self):
        c = SpecController({"mtp": 0.8}, 1, probe_every=0)
        c.observe(PLAIN, 0, 0, 5000.0)
        c.observe(PLAIN, 0, 0, 10.0)
        self.assertEqual(c.step_ms(PLAIN), 10.0)

    def test_plain_choice_still_probes_drafts(self):
        c = SpecController({"lookup": 0.9}, 2, probe_every=8)
        run(c, lambda s, k: 10 + 9 * k, {"lookup": 0.0}, 200)
        self.assertGreater(c.counts[("lookup", 2)], 5)

    def test_observe_rejects_impossible_counts(self):
        c = SpecController({"mtp": 0.8}, 2)
        for bad in [(3, 0), (1, 2), (-1, 0)]:
            with self.assertRaises(ValueError):
                c.observe(("mtp", 2), *bad, 1.0)

    def test_acceptance_after_first_rejection_is_untouched(self):
        c = SpecController({"mtp": 0.5}, 3, ema=0.5)
        c.observe(("mtp", 3), 3, 1, 1.0)
        self.assertEqual(c.accept["mtp"], [0.75, 0.25, 0.5])


class Layering(unittest.TestCase):
    def test_module_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None\n"
                "import plugin_sdk.speculation, runtime.speculation_controller")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": str(_REPO / "src/platform/python")})


if __name__ == "__main__":
    unittest.main()
