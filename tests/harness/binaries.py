"""Where cargo put the host binary and SDK examples that tests and replays drive.

The target directory follows cargo: ``$CARGO_TARGET_DIR`` (relative to the repository
root when relative), else ``target/``. The profile comes from ``$MUXRT_PROFILE``;
``python3 -m tests`` sets it from ``--profile`` (default ``debug``, which is what
``cargo build --workspace --all-targets`` produces). Outside the runner it defaults to
``release``, the build that benchmark replays measure.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = "cargo build --workspace --all-targets --locked"


def profile():
    return os.environ.get("MUXRT_PROFILE", "release")


def target(profile_name=None):
    return ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / (profile_name or profile())


def muxrt(profile_name=None):
    """The ``muxrt`` host binary of the selected profile."""
    return target(profile_name) / "muxrt"


def example(name, profile_name=None):
    """An SDK example such as ``stream_input`` or ``relocate``."""
    return target(profile_name) / "examples" / name
