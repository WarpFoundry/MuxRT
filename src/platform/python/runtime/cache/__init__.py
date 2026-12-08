"""Runtime cache management: device-neutral page bookkeeping.

Owner: this package owns page tables, reuse, retirement and the pool budget. A device plugin
supplies only a ``DeviceAllocator`` (allocate, free, size, events); it never keeps its own
page accounting. Nothing here may import a device library.
"""
