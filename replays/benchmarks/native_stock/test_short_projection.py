import unittest
from unittest.mock import patch

from short_projection import EXTENDED, ORDER, SIZES, audit


def fixture(extended):
    sizes = EXTENDED if extended else SIZES

    def row(n, width, count):
        return dict(n=n, ns=1, tokens=[[1]*count for _ in range(width)])

    runs = []
    for name in ORDER:
        rows = [row(n, 1, count) for count in [1]*9+[32] for n in sizes]
        rows.extend(row(n, 2, 16) for n in (32, 63, 96, 127, 128))
        run = dict(engine=name, worker=name, rows=rows, sessions=4, version="test",
                   context=1024, layout=None, bf16_reduction="full")
        if extended:
            run["first"] = [row(n, 1, 1) for n in sizes]
        runs.append(run)
    return dict(extended=extended, runs=runs)


@patch("builtins.print")
class ShortProjectionTests(unittest.TestCase):
    def test_old_and_extended(self, log):
        old = fixture(False)
        del old["extended"]
        audit(old)
        audit(fixture(True))

    def test_missing_first_use(self, log):
        data = fixture(True)
        for run in data["runs"]:
            del run["first"]
        with self.assertRaisesRegex(ValueError, "first-use"):
            audit(data)

    def test_first_and_warm_tokens_checked(self, log):
        for field in ("first", "rows"):
            data = fixture(True)
            data["runs"][2][field][EXTENDED.index(184)]["tokens"][0][0] = 9
            with self.assertRaisesRegex(ValueError, "token mismatch at 184"):
                audit(data)
