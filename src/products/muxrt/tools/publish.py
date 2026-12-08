"""Package an explicit list of local files as digest-addressed objects for a trusted catalog."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def publish(directory, files, url):
    result = {}
    directory.mkdir(parents=True, exist_ok=True)
    for item in files:
        role, sep, src = item.partition("=")
        name = Path(role)
        if (
            not sep
            or name.is_absolute()
            or ".." in name.parts
            or not name.parts
            or role in result
        ):
            raise ValueError(f"invalid or duplicate release role {role}")
        src = Path(src)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            staged = Path(temp.name)
            try:
                with src.open("rb") as stream:
                    shutil.copyfileobj(stream, temp)
                temp.flush()
                with staged.open("rb") as data:
                    digest = hashlib.file_digest(data, "sha256").hexdigest()
                os.replace(staged, directory / digest)
            finally:
                staged.unlink(missing_ok=True)
        result[role] = dict(
            source=url.rstrip("/") + "/" + digest,
            sha256=digest,
            executable=os.access(src, os.X_OK),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("objects", type=Path)
    p.add_argument("url")
    p.add_argument("files", nargs="+", metavar="ROLE=FILE")
    a = p.parse_args()
    print(json.dumps(publish(a.objects, a.files, a.url), indent=2))
