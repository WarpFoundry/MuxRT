"""Entry point for the unpacked graph builder."""
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    if sys.argv[1:2] == ["--measure-widths"]:
        from graph.widths import main as widths
        return widths(sys.argv[2:], host=root.parents[1]/"bin/muxrt")
    if sys.argv[1:2] == ["--measure"]:
        from graph.measure import main as measure
        from graph.gpu_monitor import Monitor
        return measure(Monitor, sys.argv[2:], host=root.parents[1]/"bin/muxrt")
    if sys.argv[1:2] in (["--route"], ["--select"]):
        # Bind policies to the same installation that invoked this builder.
        if sys.argv[1] == "--route":
            from graph.routes import main as deploy
        else:
            from graph.batch import main as deploy
        deploy(sys.argv[2:], host=root.parents[1]/"bin/muxrt")
    else:
        from graph.cli import main as build
        build(root/"worker")


if __name__ == "__main__":
    main()
