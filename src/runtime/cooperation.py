"""Read the instance-owned scheduling hint at a model's cooperative boundaries."""

import mmap
import os

_page = None


def attach():
    global _page
    path = os.environ.get("MUXRT_WORKER_YIELD_PAGE")
    if path:
        with open(path, "rb") as stream:
            _page = mmap.mmap(stream.fileno(), 1, access=mmap.ACCESS_READ)


def yield_requested():
    return _page is not None and _page[0] != 0
