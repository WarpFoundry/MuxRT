"""Generic host-buffer prefixes operate with the system Python and no tensor library."""

import mmap
import sys
from pathlib import Path
from unittest import TestCase, main

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.buffer_prefix import BufferPrefixPool


class HostBuffers(TestCase):
    def test_complete_boundary_and_atomic_restore(self):
        pool = BufferPrefixPool(2 * mmap.PAGESIZE, "local")
        inputs = [bytearray(b"abcd"), bytearray(b"xyz")]
        pool.publish("local", [1], inputs)
        inputs[0][:] = b"defg"
        pool.publish("local", [1, 2, 3], inputs)
        outputs = [bytearray(4), bytearray(3)]
        hit = pool.restore_into("local", [1, 2, 9], outputs)
        self.assertEqual((hit["matched_units"], hit["restored_units"]), (2, 1))
        self.assertEqual(outputs, [b"abcd", b"xyz"])
        self.assertEqual(hit["resident_bytes"], {"cpu:0": mmap.PAGESIZE})
        self.assertEqual(hit["copied_bytes"], 7)

        def allocate(position, sizes):
            self.assertEqual((position, sizes), (3, (4, 3)))
            return outputs

        pool.restore_into("local", [1, 2, 3], allocate)
        self.assertEqual(outputs[0], b"defg")
        for bad in (bytearray(2), memoryview(outputs[0])[1:], b"xyz"):
            with self.assertRaises(ValueError):
                pool.restore_into("local", [1], [outputs[0], bad])
            self.assertEqual(outputs[0], b"defg")
        pool.publish("unknown", [2], inputs)
        self.assertEqual(pool.restore_into(None, [1], outputs)["restored_units"], 0)
        self.assertEqual(pool.restore_into("local", [2], outputs)["matched_units"], 0)
        self.assertEqual(
            pool.restore_into("local", [1, 2, 3], outputs, limit=2)["restored_units"], 1
        )

    def test_equal_size_replacement_changes_backing_generation(self):
        pool = BufferPrefixPool(mmap.PAGESIZE, "local")
        pool.publish("local", [0], [b"first"])
        original = pool.resident_pool_bytes()["cpu:0"]
        pool.publish("local", [0], [b"first"])
        self.assertEqual(original, pool.resident_pool_bytes()["cpu:0"])
        pool.publish("local", [1], [b"other"])
        new = pool.resident_pool_bytes()["cpu:0"]
        self.assertEqual(new["allocated"], original["allocated"])
        self.assertGreater(new["allocation_generation"], original["allocation_generation"])

    def test_lru_loan_and_full_mapping_release(self):
        mib = 1 << 20
        pool = BufferPrefixPool(3 * mib, "local")
        src = bytearray(mib)
        for key in [1, 2]:
            pool.publish("local", [key], [src])
        pool.publish("local", [3], [b""])
        self.assertEqual(pool.revoke_pool("cpu:0", 3), 1)
        pool.restore_into("local", [1], [src])
        result = pool.trim_memory("cpu:0", 1)
        self.assertEqual(
            (result["cache_released_mib"], result["unmapped_bytes"]), (1, mib)
        )
        self.assertEqual(pool.restore_into("local", [2], [src])["restored_units"], 0)
        pool.publish("local", [3], [bytes(mib + 1)])
        self.assertEqual(
            pool.resident_demand()["optional_cache_growth"]["debt_target_mib"], 0
        )
        pool.grow_cache("cpu:0", 2)
        pool.publish("local", [3], [bytes(mib + 1)])
        self.assertEqual(
            pool.resident_pool_bytes()["cpu:0"]["allocated"], 2 * mib + mmap.PAGESIZE
        )
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    main()
