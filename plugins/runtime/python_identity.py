"""Report Python's installed distribution versions without importing model code."""

from importlib import metadata
import json
import sys

if __name__ == "__main__":
    versions = []
    for distribution in metadata.distributions():
        info = distribution.metadata
        if name := info.get("Name"):
            versions.append((name, info.get("Version", "")))
    print(json.dumps([sys.version, sorted(versions)]))
