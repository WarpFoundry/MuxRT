import unittest

from check_stream_retention import missing_successes, visible


class RetentionTest(unittest.TestCase):
    def test_simultaneous_loss_does_not_clear_history(self):
        previous = [{"a", "b"}, {"a"}]
        current = [{"a"}, {"a"}]
        self.assertEqual(missing_successes(previous, current, current), [{"b"}, {"b"}])

    def test_matching_each_order_is_not_enough(self):
        current = [{"a"}, {"b"}]
        self.assertEqual(missing_successes([], current, current), [{"b"}, {"a"}])

    def test_compare_before_first_stop(self):
        self.assertEqual(visible([1, 2, 3, 4], {2, 4}), [1])
        self.assertEqual(visible([1, 2, 3], {4}), [1, 2, 3])

    def test_new_successes_are_allowed(self):
        native = [{"a", "b", "c"}, {"a", "b"}]
        self.assertEqual(missing_successes([{"b"}], [{"a"}, {"a"}], native), [set(), set()])
