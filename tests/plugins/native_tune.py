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

        initial = run("resolve", deployment)["plans"][0]
        cold = initial["options"]
        assert "layout_timing" not in cold["muxrt_resolution"]
        strict = {"batches": [
            {"count": 1, "require_phase_gains": True,
             "jobs": [job([1, 2, 3, 4] * length + [i + 10], 12) for i in range(width)]}
            for length, width in [(8, 1), (32, 2)]
        ]}
        if initial.get("profile") == "resident":
            strict["compare_profiles"] = True
        for workload in ([job([1, 2, 3, i], 16) for i in (4, 5)],
                         [job([9707, 11, 1879, 358, 646, 1520] * 160, 1)], strict):
            batch.write_text(json.dumps(workload))
            report = run("tune", deployment, batch)
            record = cache / "layout-timings" / report["key"]
            assert json.loads(record.read_text()) == report
            assert "input_ids" not in record.read_text()
            samples = report["samples"]
            assert len(samples) >= 2 and samples[0]["layout"] is None
            assert samples[-1]["layout"] == cold["muxrt_resident_layout"]
            if workload is strict and strict.get("compare_profiles"):
                # Keep the file-backed report intact while checking the
                # alternate profile against the same reference batches.
                alternate = [report["smaller_profile"], *report.get("smaller_layouts", [])]
                samples = samples + alternate
            else:
                assert "smaller_profile" not in report
            for row in samples:
                if workload is strict:
                    assert [b["batch_width"] for b in row["batches"]] == [1, 2]
                    assert all(b["require_phase_gains"] for b in row["batches"])
                else:
                    assert row["batch_width"] == len(workload)
                assert row["first_output_us"] + row["remaining_us"] == row["total_us"]
            eligible = samples
            if workload is strict:
                eligible = [samples[0]] + [
                    s for s in samples[1:] if all(
                        candidate[key] < base[key] and candidate["phase_medians"][key] < base["phase_medians"][key]
                        for base, candidate in zip(samples[0]["batches"], s["batches"])
                        for key in ("first_output_us", "remaining_us")
                    )
                ]
            best = min(eligible, key=lambda s: s["total_us"])
            plan = run("resolve", deployment)["plans"][0]
            options = plan["options"]
            if "smaller_profile" in report:
                assert plan["profile"] == ("single-copy" if any(best is s for s in alternate) else "resident")
                assert "smaller_plan" not in options["muxrt_resolution"]
            assert options["muxrt_resolution"]["layout_timing"] == best
            assert options.get("muxrt_resident_layout") == best["layout"]
            print(deployment, [(s["layout"], s["total_us"]) for s in samples], flush=True)

        batch.write_text("[]")
        failed = subprocess.run([binary, "tune", deployment, batch], env=env, capture_output=True)
        assert failed.returncode and b"nonempty batch" in failed.stderr
        assert json.loads(record.read_text()) == report
        # A stable base output can still violate an external reference.
        bad = dict(job([1, 2, 3, 4], 1), expected_output={"token_ids": [-1]})
        batch.write_text(json.dumps([bad]))
        failed = subprocess.run([binary, "tune", deployment, batch], env=env, capture_output=True)
        assert failed.returncode and b"differs from expected_output" in failed.stderr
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
