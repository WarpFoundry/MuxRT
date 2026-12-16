"""Check measured BF16 views across fresh native service processes."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory


def launch(binary, catalog, env, name, length):
    with subprocess.Popen([binary, "run", catalog], text=True, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def call(msg):
            print(json.dumps(msg), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply
        try:
            job = dict(id="0", model=name, task="generate",
                       input=dict(input_ids=list(range(1, length+1)), max_new_tokens=8))
            tokens = call(job)["ok"]["token_ids"]
            row, = call(dict(instances=True))["instances"].values()
            report = row["load_report"]
            assert len(tokens) == 8 and report["bf16_prefill_probe_tokens"] == length
            sample = dict(tokens=tokens, load_ms=row["lifecycle"]["last_load_ms"],
                        restored=report["bf16_prefill_timings_restored"],
                        grant=report["bf16_prefill_grant_bytes"], views=report["bf16_prefill_views"])
        finally:
            proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
        return sample


def verify(binary, model, output, budget_mib):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle, cache = root/"bundle", root/"cache"
        env = dict(os.environ, MUXRT_CACHE=str(cache))
        subprocess.run([binary, "import", model, bundle, "--max-sessions", "4"],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        path = bundle/"deploy.json"
        config = json.loads(path.read_text())
        catalog = bundle/"resolved.json"

        def resolve():
            return json.loads(subprocess.check_output([binary, "resolve", path], env=env))

        inventory = resolve()
        queue, = inventory["plans"][0]["compute"]
        domain = inventory["compute_devices"][queue]["pool_domain"]

        def configure(budget):
            config["memory_limits_mib"] = {domain: budget}
            path.write_text(json.dumps(config))
            frozen = resolve()
            plan, = frozen["plans"]
            layout = plan["options"].get("muxrt_resident_layout", "")
            if not layout.startswith("prefill-measured-"):
                raise ValueError("enable measured views and choose a budget with a partial grant")
            assert frozen["devices"][domain] == budget and plan["compute"] == [queue]
            catalog.write_text(json.dumps(frozen))
            return plan

        plan = configure(budget_mib)
        layout = plan["options"]["muxrt_resident_layout"]
        length = int(layout.split("-")[2])
        results = dict(model=plan["model"], worker=plan["release"]["worker"]["sha256"],
                       budget_mib=budget_mib, layout=layout, trials=[])
        samples = results["trials"]

        def run(hit):
            sample = launch(binary, catalog, env, plan["model"], length)
            assert sample["restored"] is hit
            if samples:
                assert sample["tokens"] == samples[0]["tokens"]
            assert sum(v["bytes"]*v["copies"] for v in sample["views"]) <= sample["grant"]
            return sample

        def record():
            # Only inspect this test's private cache.
            files = [f for f in (cache/"kernel-timings").glob("*.bin")
                     if f.read_bytes()[8:].startswith(b"muxrt-views-v3/")]
            path, = files
            return path

        # Warm filesystem, driver JIT and ordinary kernel tables first.
        warm = run(False)
        for hit in (False, True, True, False, False, True, True, False):
            if not hit:
                record().unlink()
            sample = run(hit)
            assert sample["grant"] == warm["grant"] and sample["tokens"] == warm["tokens"]
            if hit:
                assert sample["views"] == samples[-1]["views"]
            samples.append(sample)
        record().write_bytes(b"truncated")
        results["repair"] = run(False)
        repaired = run(True)
        assert repaired["views"] == results["repair"]["views"]
        smaller = plan["resident_mib"][domain] + plan["work_mib"][domain] - 1
        reduced = configure(smaller)
        assert reduced["options"]["muxrt_resident_layout"] != layout
        results["smaller"] = run(False)
        assert results["smaller"]["grant"] < warm["grant"]
        assert run(True)["views"] == results["smaller"]["views"]
        configure(budget_mib)
        assert run(True)["views"] == repaired["views"]
        output.write_text(json.dumps(results) + "\n")
        print(model.name, layout, "median load ms, miss and hit",
              [round(statistics.median(t["load_ms"] for t in samples if t["restored"] == hit), 2)
               for hit in (False, True)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--budget-mib", type=int, required=True)
    verify(**vars(parser.parse_args()))
