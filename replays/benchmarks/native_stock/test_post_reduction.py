import unittest
from pathlib import Path

from post_reduction import variant


class PostReduction(unittest.TestCase):
    base = (Path(__file__).resolve().parents[3]/"extensions/dense-cuda/full_window.cuh").read_text()

    def test_strip_only_wide_post(self):
        old = "if (grouped_post_norm) grouped_rms<true,false,true><<<n,512>>>(compact ? q : x,b.post,norm,eps,out);"
        striped = variant(self.base, "striped")
        self.assertNotIn(old, striped)
        self.assertEqual(striped.replace("post_rms<true><<<n,256>>>", old+"\n            else post_rms<true><<<n,256>>>"),
                         self.base)

    def test_compensation_keeps_other_paths(self):
        result = variant(self.base, "compensated")
        self.assertEqual(result.count("stable_rms<true,true><<<n,320>>>"), 1)
        self.assertIn("else post_rms<true><<<n,256>>>", result)
        for line in self.base.splitlines():
            if "<<<" in line and "if (grouped_post_norm) grouped_rms" not in line:
                self.assertIn(line, result)

    def test_changed_or_duplicate_site(self):
        for name in ("striped", "compensated"):
            with self.assertRaises(ValueError):
                variant(self.base*2, name)
            with self.assertRaises(ValueError):
                variant(self.base.replace("grouped_rms<true,false,true>", "new_path"), name)
