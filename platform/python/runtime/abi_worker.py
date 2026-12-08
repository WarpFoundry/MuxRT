"""Run a package-owned ABI worker with its sibling modules and the engine's Python SDK."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    entry = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = sys.argv[1:]
    # The platform's Python root, then the distribution root that holds composed plugins.
    python = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(entry.parent), str(python), str(python.parents[1])]
    runpy.run_path(str(entry), run_name="__main__")
