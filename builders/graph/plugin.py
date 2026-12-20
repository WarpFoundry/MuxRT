"""Installed checkpoint graph frontends. The native host owns plugin selection."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="muxrt import", allow_abbrev=False)
    for key in ("source", "checkpoint", "staged"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    try:
        profile = json.loads(args.staged.read_text())
        if "denoiser" not in profile:
            parser.error("installed plugin has no supported graph frontend")
        from denoiser import build
        plan = json.loads(args.plan.read_text()) if args.plan else None
        if args.plan and not isinstance(plan, dict):
            parser.error("expected an implementation plan object")
        args.staged.write_text(build(args.source, args.checkpoint, args.staged, plan))
    except (ImportError, ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
