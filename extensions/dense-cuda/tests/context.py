"""Exercise both 4096-token page tables in a single installed service."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(root, model, work):
    cli = root/"bin/muxrt"
    installed = list(root.glob("plugins/*/plugin.json"))
    assert installed
    original = [path.read_bytes() for path in installed]
    target = work/"imported"
    subprocess.run([cli, "import", model, target, "--context-tokens", "4096"],
                   check=True, stdout=subprocess.DEVNULL)
    assert [path.read_bytes() for path in installed] == original
    name = json.loads((target/"package/muxrt_model.json").read_text())["model"]
    plan = json.loads(subprocess.check_output([cli, "resolve", target/"deploy.json"]))["plans"][0]
    assert plan["context"] == 4096 and plan["max_sessions"] == 2
    with subprocess.Popen([cli, "run", target/"deploy.json"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def send(i, count):
            ids = [9707, 11, 1879, 358, 646, 1520]*672
            if i in (2, 5):
                ids = ids[::-1]
            job = dict(model=name, id=str(i), task="generate", trace=True,
                       input=dict(input_ids=ids, max_new_tokens=count))
            print(json.dumps(job), file=proc.stdin, flush=True)

        def receive():
            result = json.loads(proc.stdout.readline())
            assert len(result["ok"]["token_ids"]) == 65, result.get("error")
            assert result["trace"][-1]["resources"]["cached_tokens"] == 4096
            return result

        send(0, 65)
        solo = receive()
        send(5, 65)
        other = receive()
        assert solo["ok"]["token_ids"] != other["ok"]["token_ids"]
        send(1, 65)
        send(2, 65)
        pair = [receive(), receive()]
        assert {r["id"] for r in pair} == {"1", "2"}
        for row in pair:
            assert any(t["phase"] == "decode" and t["batch_width"] == 2 for t in row["trace"])
            expected = solo if row["id"] == "1" else other
            assert row["ok"]["token_ids"] == expected["ok"]["token_ids"]
        send(3, 66)
        rejected = json.loads(proc.stdout.readline())
        assert "ok" not in rejected and "context" in str(rejected), rejected
        send(4, 65)
        assert receive()["ok"]["token_ids"] == solo["ok"]["token_ids"]
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
    print(model.name, "paired decode, overflow and page reuse passed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    with TemporaryDirectory() as work:
        verify(**vars(parser.parse_args()), work=Path(work))
