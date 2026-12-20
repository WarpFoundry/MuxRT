import argparse
import json
from pathlib import Path
from .ir import apply_plan
from .frontends import torch_graph, onnx_graph


def main(worker=None):
    policies = ("For measured policies use muxrt import --graph --route --help or "
                "muxrt import --graph --select --help.") if worker else None
    parser = argparse.ArgumentParser(epilog=policies,
                                     prog="muxrt import --graph" if worker else None, allow_abbrev=False,
                                     description="Build a native MuxRT graph package")
    parser.add_argument("source", type=Path, help=".pt2, .onnx or unplanned base directory with --plan")
    parser.add_argument("destination", type=Path)
    if worker is None:
        parser.add_argument("--worker", type=Path, required=True, help="trusted native executable run during packaging")
    parser.add_argument("--plan", type=Path, help="external prefix plan v1 for this graph and weights")
    parser.add_argument("--batch-size", type=int, default=1, help="concurrent generation sessions (1..8)")
    args = parser.parse_args()
    load = {".pt2": torch_graph, ".onnx": onnx_graph}.get(args.source.suffix)
    if args.source.is_dir():
        if not args.plan:
            parser.error("base graph requires --plan")
        load = None
    elif not load:
        parser.error("expected .pt2, .onnx or base graph directory")
    try:
        plan = json.loads(args.plan.read_text()) if args.plan else None
        if args.plan and not isinstance(plan, dict):
            parser.error("expected a prefix plan object")
        options = dict(worker=worker or args.worker, plan=plan, batch_size=args.batch_size)
        if load is None:
            apply_plan(args.source, args.destination, **options)
        else:
            load(args.source, stream=True).package(args.destination, **options)
    except (ImportError, ValueError, OSError) as error:
        parser.error(str(error))
