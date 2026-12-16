"""Verify four independent prompts and shrinking decode graph widths."""
import json
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(root, model, target):
    cli = root/"bin/muxrt"
    installed = root/"plugins/qk-norm/plugin.json"
    original = installed.read_bytes()
    subprocess.run([cli, "import", model, target, "--max-sessions", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    assert installed.read_bytes() == original
    name = json.loads((target/"package/muxrt_model.json").read_text())["model"]
    plan = json.loads(subprocess.check_output([cli, "resolve", target/"deploy.json"]))["plans"][0]
    print(model.name, plan["max_sessions"], "sessions", flush=True)
    assert plan["max_sessions"] == 4
    spans = "generate" in plan.get("open_batch", [])
    if spans:
        assert plan["open_batch_limit"]["generate"] == 2
        assert plan["step_batch"]["generate"] == 4
    with subprocess.Popen([cli, "run", target/"deploy.json"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def request(i, offset):
            ids = [9707, 11, 1879, 358, 646, 1520]*(3+i) + [16+i]
            job = dict(model=name, id=str(offset+i), task="generate", trace=True,
                       input=dict(input_ids=ids, max_new_tokens=16+8*i))
            return job

        def read():
            row = json.loads(proc.stdout.readline())
            assert "ok" in row, row
            return row

        solo = []
        for i in range(4):
            print(json.dumps(request(i, 0)), file=proc.stdin, flush=True)
            solo.append(read()["ok"]["token_ids"])
        for offset in (4, 8):
            jobs = [request(i, offset) for i in range(4)]
            if offset == 4:
                for job in jobs:
                    print(json.dumps(job), file=proc.stdin, flush=True)
            else:
                print(json.dumps(jobs), file=proc.stdin, flush=True)
            widths = set()
            for _ in jobs:
                row = read()
                i = int(row["id"])-offset
                if offset == 8 and spans:
                    assert row["trace"][0]["batch_width"] == 2
                widths.update(t["batch_width"] for t in row["trace"] if t["phase"] == "decode")
                tokens = row["ok"]["token_ids"]
                assert tokens == solo[i], (i, tokens, solo[i])
            assert widths == {1, 2, 3, 4}
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    with TemporaryDirectory() as work:
        verify(**vars(parser.parse_args()), target=Path(work)/"model")
