"""Exercise optional Qwen3-4B layout selection on an idle CUDA device."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def job(ids, count):
    return {"task": "generate", "input": {"input_ids": ids, "max_new_tokens": count}}


def check(binary, deployment):
    with TemporaryDirectory() as directory:
        cache = Path(directory)
        env = dict(os.environ, MUXRT_CACHE=directory)
        batch = cache / "batch.json"

        def run(*args):
            return json.loads(subprocess.check_output([binary, *args], env=env))

        def resolve():
            return run("resolve", deployment)["plans"][0]["options"]

        cold = resolve()
        assert "layout_timing" not in cold["muxrt_resolution"]
        for jobs in ([job([1, 2, 3, i], 16) for i in (4, 5)],
                     [job([9707, 11, 1879, 358, 646, 1520] * 160, 1)]):
            batch.write_text(json.dumps(jobs))
            report = run("tune", deployment, batch)
            record = cache / "layout-timings" / report["key"]
            assert json.loads(record.read_text()) == report
            assert "input_ids" not in record.read_text()
            samples = report["samples"]
            assert len(samples) >= 2 and samples[0]["layout"] is None
            assert samples[-1]["layout"] == cold["muxrt_resident_layout"]
            for row in samples:
                assert row["batch_width"] == len(jobs)
                assert row["first_output_us"] + row["remaining_us"] == row["total_us"]
            best = min(samples, key=lambda s: s["total_us"])
            options = resolve()
            assert options["muxrt_resolution"]["layout_timing"] == best
            assert options.get("muxrt_resident_layout") == best["layout"]
            print(deployment, [(s["layout"], s["total_us"]) for s in samples], flush=True)

        batch.write_text("[]")
        failed = subprocess.run([binary, "tune", deployment, batch], env=env, capture_output=True)
        assert failed.returncode and b"nonempty batch" in failed.stderr
        assert json.loads(record.read_text()) == report
        record.write_text("{")
        assert resolve()["muxrt_resident_layout"] == cold["muxrt_resident_layout"]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("deployment", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.deployment:
        check(args.binary, path)
