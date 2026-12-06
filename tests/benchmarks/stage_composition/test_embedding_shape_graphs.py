"""Exercise release-local capture ownership without loading a device library."""

from types import SimpleNamespace
import unittest

from .embedding_shape_graphs import bind, bind_exact


class EncoderShapes(unittest.TestCase):
    def test_select_smallest_cover_and_keep_activation_local(self):
        def activate(tag):
            calls = []
            def capture(_backend, rows, tokens, _encode):
                calls.append((rows, tokens))
                return lambda *_: (tag, rows, tokens)
            forward = bind(None, [(3, 4), (2, 6), (1, 3), (2, 6)], capture, None,
                           lambda *_: "eager", 8, 12)
            return calls, lambda r, t: forward(SimpleNamespace(shape=(r, t)), None, None)

        captures, first = activate("first")
        _, second = activate("second")
        self.assertEqual(captures, [(1, 3), (2, 6), (3, 4)])
        self.assertEqual(first(1, 2), ("first", 1, 3))
        self.assertEqual(first(2, 4), ("first", 2, 6))
        self.assertEqual(second(3, 4), ("second", 3, 4))
        self.assertEqual(first(3, 5), "eager")
        self.assertEqual(first(1, 8), "eager")
        self.assertEqual(len(captures), 3)

    def test_exact_provider_keeps_base_padding_and_skips_shadowed_captures(self):
        calls = []
        def capture(_backend, rows, tokens, _encode):
            calls.append((rows, tokens))
            return lambda *_: (rows, tokens)
        forward = bind_exact(None, [(4, 32), (1, 32), (1, 64), (1, 64)], capture, None,
                             lambda *_: "eager", 8, 128)
        self.assertEqual(calls, [(4, 32), (1, 64)])
        self.assertEqual(forward(SimpleNamespace(shape=(1, 8)), None, None), (4, 32))
        self.assertEqual(forward(SimpleNamespace(shape=(1, 64)), None, None), (1, 64))
        self.assertEqual(forward(SimpleNamespace(shape=(1, 63)), None, None), "eager")

    def test_reject_invalid_later_shape_before_the_first_allocation(self):
        def capture(*_):
            self.fail("allocated an unusable collection of graphs")
        for shape in ((5, 2), (1, 20), (True, 1), (2, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                bind(None, [(1, 2), shape], capture, None, None, 4, 16)
