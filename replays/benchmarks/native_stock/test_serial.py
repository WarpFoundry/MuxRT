"""Reject mismatched policies, inputs, timing boundaries and concurrency."""
import unittest

from check_serial import DATA, check_configuration, measure, read, serial_panel


class Serial(unittest.TestCase):
    def setUp(self):
        self.native = read(DATA/"serial", "bf16-native")
        self.panel = serial_panel(self.native["tokenizer"])
        self.stock = read(DATA/"serial", "bf16-vllm")

    def config(self):
        check_configuration("bf16", self.panel, self.native, self.stock)

    def test_identity(self):
        self.config()
        self.stock["runtime"]["reduction"]["bf16_reduced"] = True
        with self.assertRaises(ValueError):
            self.config()

    def test_schedule(self):
        self.panel[0][0][0][0] += 1
        with self.assertRaises(ValueError):
            self.config()

    def test_native(self):
        measure(self.panel, self.native, True)
        self.native["trials"][0][0]["trace"][3][2] = 2
        with self.assertRaises(ValueError):
            measure(self.panel, self.native, True)

    def test_external(self):
        measure(self.panel, self.stock, False)
        self.stock["trials"][0][0]["wall_us"] = 1
        with self.assertRaises(ValueError):
            measure(self.panel, self.stock, False)


if __name__ == "__main__":
    unittest.main()
