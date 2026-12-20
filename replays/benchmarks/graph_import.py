"""Measure Linux importer peak RSS on a fixed worker and check every deployment file."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(roots, worker, source):
    if sys.platform != "linux":
        raise RuntimeError("this replay uses Linux ru_maxrss in KiB")
    # Fresh interpreter per sample. Exclude native inspection and parent RSS.
    script = """import resource, runpy
runpy.run_module('builders.graph', run_name='__main__')
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""
    files = None
    rss = {name: [] for name in roots}
    for order in (list(roots), list(reversed(roots))):
        for name in order:
            with TemporaryDirectory() as scratch:
                dest = Path(scratch)/"deployment"
                output = subprocess.check_output([sys.executable, "-B", "-c", script, source, dest,
                                                  "--worker", worker], cwd=roots[name], text=True)
                rss[name].append(int(output))
                current = {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()}
                if files is None:
                    files = current
                    if not {"mapping.json", "deploy.json", "package/muxrt_model.json",
                            "package/weights.bin", "package/worker"} <= files.keys():
                        raise ValueError("incomplete deployment")
                if files != current or current["package/worker"] != digest(worker):
                    raise ValueError("deployment bytes changed")
    return dict(source_sha256=digest(source), files_sha256=files, peak_kib=rss,
                median_mib={name: median(samples)/1024 for name, samples in rss.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "worker", "source"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    roots = dict(baseline=args.baseline.resolve(), candidate=args.candidate.resolve())
    if roots["baseline"] == roots["candidate"]:
        parser.error("provide two separate importer roots")
    print(json.dumps(compare(roots, args.worker.resolve(), args.source.resolve()), indent=2))
