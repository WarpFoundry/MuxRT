import argparse
import json
from pathlib import Path
from .frontends import torch_graph, onnx_graph

parser = argparse.ArgumentParser(description="Build a native MuxRT graph package")
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
parser.add_argument("--worker", type=Path, required=True, help="trusted native executable run during packaging")
parser.add_argument("--plan", type=Path, help="external prefix plan v1 for this graph and weights")
parser.add_argument("--batch-size", type=int, default=1, help="concurrent generation sessions (1..8)")
args = parser.parse_args()
load = {".pt2": torch_graph, ".onnx": onnx_graph}.get(args.source.suffix)
if not load:
    parser.error("expected .pt2 or .onnx")
plan = json.loads(args.plan.read_text()) if args.plan else None
if args.plan and not isinstance(plan, dict):
    parser.error("expected a prefix plan object")
load(args.source).package(args.destination, args.worker, plan=plan, batch_size=args.batch_size)
