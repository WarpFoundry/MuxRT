"""Verify mixed output modes on the packaged dense generation worker."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def check(binary, checkpoint):
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "model"
        subprocess.run([binary, "import", checkpoint, target], check=True, stdout=subprocess.DEVNULL)

        def job(key, length, stream=False):
            payload = dict(input_ids=[9707, 11, 1879], max_new_tokens=length)
            if stream:
                payload.update(stream=True)
            return dict(id=key, model=checkpoint.name, task="generate", input=payload)

        groups = [[job("stream", 8, True), job("plain", 8)],
                  [job("single", 1, True), job("short", 3, True)]]
        packets = "".join(json.dumps(group) + "\n" for group in groups)
        replies = subprocess.check_output([binary, "run", target / "deploy.json"],
                                          input=packets, text=True, timeout=120)
        frames = {j["id"]: [] for group in groups for j in group}
        for line in replies.splitlines():
            frame = json.loads(line)
            frames[frame["id"]].append(frame)
        reference = frames["plain"][0]["ok"]["token_ids"]
        assert len(reference) == 8 and len(frames["plain"]) == 1
        for key, length in (("stream", 8), ("single", 1), ("short", 3)):
            rows = frames[key]
            assert len(rows) == length
            for index, row in enumerate(rows[:-1]):
                assert row == dict(id=key, delta=dict(index=index, token_id=reference[index]))
            assert "delta" not in rows[-1] and rows[-1]["ok"]["token_ids"] == reference[:length]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    check(args.binary, args.checkpoint)
