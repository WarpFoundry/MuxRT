import argparse
from pathlib import Path
from .frontends import torch_graph, onnx_graph

parser = argparse.ArgumentParser(description="Build a native MuxRT graph package")
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
parser.add_argument("--worker", type=Path, required=True)
parser.add_argument("--mode", choices=("full", "prefix", "replay"), default="full",
                    help="run once, infer append-only state, or recompute each prefix")
args = parser.parse_args()
load = {".pt2": torch_graph, ".onnx": onnx_graph}.get(args.source.suffix)
if not load:
    parser.error("expected .pt2 or .onnx")
load(args.source).package(args.destination, args.worker, mode=args.mode)
