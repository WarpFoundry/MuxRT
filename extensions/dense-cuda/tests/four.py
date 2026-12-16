"""Verify four independent prompts and shrinking decode graph widths."""
import json
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify_storage(cli, target, name, profiles, domain):
    # With these prompts, cuBLAS and the cached FP32 decode tree can
    # agree on the first token but diverge within the next five tokens.
    batches = [[dict(id=str(4*i+j), model=name, task="generate",
                     input=dict(input_ids=[1, 2, 3, 4]*(length//4-1)+[1, 2, 3, 20+j],
                                max_new_tokens=16))
                for j in range(4)] for i, length in enumerate((32, 128))]
    requests = "".join(json.dumps(batch)+"\n" for batch in batches)
    deployment = json.loads((target/"deploy.json").read_text())
    reference = None
    if isinstance(profiles, list):
        cases = [(profile, 0, None) for profile in profiles]
        base, compact = profiles
        offers = compact["worker_options"].get("muxrt_resident_layouts", [])
        if offers:
            spare = base["resident_mib"]["$device"] - compact["resident_mib"]["$device"] - 1
            eligible = [o for o in offers if o["extra_mib"] <= spare and not o.get("calibration_only")]
            if not eligible and any(o["extra_mib"] <= spare for o in offers):
                cases.append((compact, spare, None))
            if eligible:
                cases.extend([(compact, eligible[0]["extra_mib"]-1, None),
                              (compact, eligible[0]["extra_mib"], eligible[0]["id"]),
                              (compact, eligible[-1]["extra_mib"], eligible[-1]["id"])])
    else:
        offers = profiles.get("worker_options", {}).get("muxrt_resident_layouts", [])
        if not offers or not offers[0]["id"].startswith(("prefill-attention-", "prefill-measured-")):
            return
        cases = [(profiles, offers[0]["extra_mib"]-1, None)]
        cases.extend((profiles, offer["extra_mib"], offer["id"]) for offer in (offers[0], offers[-1]))
    for profile, extra, layout in cases:
        cap = extra + sum(profile[key]["$device"] for key in ("resident_mib", "work_mib"))
        path = target/"storage.json"
        path.write_text(json.dumps(dict(deployment, memory_limits_mib={domain: cap})))
        catalog = subprocess.check_output([cli, "resolve", path])
        plan, = json.loads(catalog)["plans"]
        if "profile" in profile:
            assert plan["profile"] == profile["profile"]
        assert plan["options"].get("muxrt_resident_layout") == layout
        if layout:
            assert plan["resident_mib"][domain] == profile["resident_mib"]["$device"] + extra
        snapshot = target/"storage.resolved.json"
        snapshot.write_bytes(catalog)
        rows = subprocess.check_output([cli, "run", snapshot], input=requests, text=True)
        answers = {r["id"]: r["ok"]["token_ids"] for r in map(json.loads, rows.splitlines())}
        assert len(answers) == 8 and all(len(ids) == 16 for ids in answers.values())
        if reference is not None:
            assert answers == reference, "changing storage changed generated tokens"
        reference = answers


def verify(root, model, target):
    cli = root/"bin/muxrt"
    installed = list(root.glob("plugins/*/plugin.json"))
    assert installed
    original = [path.read_bytes() for path in installed]
    subprocess.run([cli, "import", model, target, "--max-sessions", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    assert [path.read_bytes() for path in installed] == original
    manifest = json.loads((target/"package/muxrt_model.json").read_text())
    name = manifest["model"]
    catalog = json.loads(subprocess.check_output([cli, "resolve", target/"deploy.json"]))
    plan, = catalog["plans"]
    queue, = plan["compute"]
    profiles = manifest["targets"]["cuda"]
    if "sm_120" in catalog["compute_devices"][queue]["features"]:
        verify_storage(cli, target, name, profiles, catalog["compute_devices"][queue]["pool_domain"])
    print(model.name, plan["max_sessions"], "sessions", flush=True)
    assert plan["max_sessions"] == 4
    spans = "generate" in plan.get("open_batch", [])
    expand = plan.get("open_batch_expand", {}).get("generate")
    if spans and plan["options"].get("bf16_reduction") == "full":
        assert expand, "missing full BF16 short opening rule"
    if expand:
        config = json.loads((target/"package/plugin.json").read_text())
        packed = plan.get("open_batch_work", {}).get("generate")
        limit = config.get("bf16_opening_limit", 1024 if packed else 128)
        minimum = 17 if plan["options"].get("paged_kv_dtype") == "BF16" else 2
        assert expand == dict(pointer="/input_ids", min_items=minimum, max_items=limit)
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
                    shared = expand and all(len(j["input"]["input_ids"]) <= limit for j in jobs)
                    assert row["trace"][0]["batch_width"] == (4 if shared else 2)
                widths.update(t["batch_width"] for t in row["trace"] if t["phase"] == "decode")
                tokens = row["ok"]["token_ids"]
                assert tokens == solo[i], (i, tokens, solo[i])
            assert widths == {1, 2, 3, 4}
        if expand:
            longest = min(limit, plan["context"]-8)
            cases = [
                (20, [minimum, min(17, longest), longest], 3),
                (30, [min(n, longest) for n in (31, 63, 97, longest)], 4),
            ]
            if limit < plan["context"]-8:
                cases.append((40, [min(40, limit), limit+1, min(55, limit), min(64, limit)], 2))
            if packed and longest >= 768:
                assert packed == dict(pointer="/input_ids", limit=2048, padded=False)
                cases.extend([
                    (50, [768, 256, 640, 384], 4),
                    (60, [768, 256, 640, 385], [3, 3, 3, 1]),
                    (70, [700]*4, 2),
                ])
            elif longest > 512 and not packed:
                cases.append((50, [longest]*4, 4))
                cases.append((60, [longest-i for i in range(3)], 3))
            # The same total and width reuse a terminal projection decision.
            # Move every internal boundary to check the new gather indices.
            if longest >= 128:
                cases.extend([
                    (80, [128, 96, 64], 3),
                    (90, [64, 100, 124], 3),
                    (100, [64, 80, 96, 112], 4),
                    (110, [112, 96, 80, 64], 4),
                ])
            if not packed and longest > 513:
                cases.append((120, [longest-1, longest, longest, longest-1], 4))
            for offset, lengths, expected in cases:
                jobs = [request(i, offset) for i in range(len(lengths))]
                reference = {}
                for job, length in zip(jobs, lengths):
                    ids = job["input"]["input_ids"]
                    job["input"]["input_ids"] = (ids * (1 + length//len(ids)))[:length]
                    job["input"]["max_new_tokens"] = 8
                    print(json.dumps(job), file=proc.stdin, flush=True)
                    job["id"] += "-batch"
                    reference[job["id"]] = read()["ok"]["token_ids"]
                print(json.dumps(jobs), file=proc.stdin, flush=True)
                widths = expected if isinstance(expected, list) else [expected]*len(jobs)
                by_id = {job["id"]: width for job, width in zip(jobs, widths, strict=True)}
                for _ in jobs:
                    row = read()
                    assert row["trace"][0]["batch_width"] == by_id[row["id"]], row
                    assert row["ok"]["token_ids"] == reference.pop(row["id"]), row
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    with TemporaryDirectory() as work:
        verify(**vars(parser.parse_args()), target=Path(work)/"model")
