"""Prepare a six-model deployment in a fresh store and check every role."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def main(binary, deployment, catalog, store, mode):
    if mode not in ("reference", "copy"):
        raise ValueError("expected reference or copy")
    store.mkdir()
    env = dict(os.environ, MUXRT_CACHE=str(store), MUXRT_LOCAL_STORAGE=mode)
    plans = json.loads(catalog.read_text())["plans"]
    if len(plans) != 6:
        raise ValueError("expected the six-model rotation")
    report = {"mode": mode}
    for key, source in [("first", deployment), ("repeat", catalog)]:
        start = perf_counter()
        rows = json.loads(subprocess.check_output([binary, "prepare", source], env=env))
        seconds = perf_counter() - start
        expected = [dict(plan=p["id"], before="local" if key == "first" else "installed",
                         after="installed") for p in plans]
        if rows != expected:
            raise ValueError(f"unexpected preparation receipt {rows}")
        report[key] = dict(seconds=seconds, rows=rows)
    links = [p for p in store.rglob("*") if p.is_symlink()]
    expected = []
    for plan in plans:
        for item in plan["release"].values():
            src = catalog.parent / item["source"]
            if mode == "reference" and not item["executable"] and src.stat().st_size >= 16 << 20:
                expected.append(src.resolve())
            else:
                suffix = "-x" if item["executable"] else "-r"
                obj = store / "objects" / (item["sha256"] + suffix)
                if obj.is_symlink() or not obj.is_file() or obj.samefile(src):
                    raise ValueError("missing private object")
    if sorted(p.resolve() for p in links) != sorted(expected):
        raise ValueError("unexpected references")
    report["links"] = len(links)
    report["linked_bytes"] = sum(p.stat().st_size for p in links)
    report["store_bytes"] = int(subprocess.check_output(["du", "-sb", store]).split()[0])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:5]), sys.argv[5])
