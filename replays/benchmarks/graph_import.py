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


def identity_probe(root, source, dest):
    script = """import json, resource, sys
from pathlib import Path
from builders.graph.frontends import onnx_graph, torch_graph
path = Path(sys.argv[1])
graph = (torch_graph if path.suffix == ".pt2" else onnx_graph)(path)
print(json.dumps(dict(identity=graph.identity(), peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
"""
    sample = json.loads(subprocess.check_output([sys.executable, "-B", "-c", script, source], cwd=root))
    mapping = json.loads((dest/"mapping.json").read_bytes())
    if sample["identity"] != {k: mapping[k] for k in ("graph_sha256", "weights_sha256")}:
        raise ValueError("direct import does not match the published graph and weights")
    return sample["peak"]


def compare(roots, worker, source, *, check_identity=False):
    if sys.platform != "linux":
        raise RuntimeError("this replay uses Linux ru_maxrss in KiB")
    # Fresh interpreter per sample. Exclude native inspection and parent RSS.
    script = """import resource, runpy
runpy.run_module('builders.graph', run_name='__main__')
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""
    files = None
    rss = {name: [] for name in roots}
    direct = {name: [] for name in roots}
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
                if check_identity:
                    direct[name].append(identity_probe(roots[name], source, dest))
    report = dict(source_sha256=digest(source), files_sha256=files, peak_kib=rss,
                  median_mib={name: median(samples)/1024 for name, samples in rss.items()})
    if check_identity:
        report["direct"] = dict(peak_kib=direct, median_mib={k: median(v)/1024 for k, v in direct.items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "worker", "source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--check-identity", action="store_true",
                        help="also measure direct Python import and verify its digests against each package")
    args = parser.parse_args()
    roots = dict(baseline=args.baseline.resolve(), candidate=args.candidate.resolve())
    if roots["baseline"] == roots["candidate"]:
        parser.error("provide two separate importer roots")
    print(json.dumps(compare(roots, args.worker.resolve(), args.source.resolve(), check_identity=args.check_identity), indent=2))
