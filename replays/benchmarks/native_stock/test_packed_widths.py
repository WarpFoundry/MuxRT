"""Ensure the fused experiment changes only the intended launch paths."""
from pathlib import Path
import unittest

from packed_widths import packed
from rms_trees import variant


class Widths(unittest.TestCase):
    source = (Path(__file__).resolve().parents[3]/"extensions/dense-cuda/full_window.cuh").read_text()

    def test_packed(self):
        for following in (8, 16):
            src = packed(self.source, following)
            self.assertEqual(src.count("if constexpr(Post || Hidden==2048 || (Hidden==1024 && !AfterDown)) v[i]=bf(v[i]);"), 1)
            probe = src.split("void grouped_post(", 1)[1].split("template<", 1)[0]
            self.assertIn("v[i]=bf(v[i]);", probe)
            self.assertNotIn("if constexpr(Post ||", probe)
            self.assertIn("grouped_post<true,true><<<n,512>>>", src)
            self.assertIn("post_rms<true><<<n,256>>>", src)
            self.assertIn("grouped_rms<true,false,true><<<n,512>>>", src)
            self.assertIn("grouped_rms<true><<<n,512>>>", src)
            self.assertEqual("striped_following<true,true><<<n,256>>>" in src, following == 8)
            self.assertEqual("grouped_rms<false,true><<<n,512>>>" in src, following == 16)

    def test_original_experiment(self):
        src = variant(self.source, 16, 8, True)
        self.assertIn("striped_following<true><<<n,256>>>", src)
        self.assertIn("grouped_rms<true,true><<<n,512>>>", src)
        self.assertIn("post_rms<true,true><<<n,256>>>", src)

    def test_missing_site(self):
        with self.assertRaises(ValueError):
            packed(self.source.replace("post_rms<true,true>", "new_launch"), 8)
