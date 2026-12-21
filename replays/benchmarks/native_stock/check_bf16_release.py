"""Audit a single-host BF16 release across both references and both launch orders."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tarfile

from vllm_runtime import bf16_kv_bytes

from check_client_burst import compare
from check_prior_answers import audit


def inventory(archive):
    """Bind reports to a trusted distribution without extracting it."""
    root = archive.name.removesuffix(".tar.gz")
    version = root.removeprefix("muxrt-").removesuffix("-linux-x86_64")
    if not version or archive.name != f"muxrt-{version}-linux-x86_64.tar.gz":
        raise ValueError("unexpected release archive name")
    with archive.open("rb") as raw:
        digest = file_digest(raw, "sha256").hexdigest()
    plugins = {}
    with tarfile.open(archive) as bundle:
        def checksum(name):
            with bundle.extractfile(name) as f:
                return file_digest(f, "sha256").hexdigest()

        host = checksum(f"{root}/bin/muxrt")
        for name in bundle.getnames():
            if name.startswith(f"{root}/plugins/") and name.endswith("/plugin.json"):
                worker = name.removesuffix("plugin.json")+"worker"
                if worker in bundle.getnames():
                    plugins[checksum(name)] = checksum(worker)
    return dict(archive_sha256=digest, version="MuxRT "+version, host_sha256=host, plugins=plugins)


def verify_installed(row, release, profile, config):
    if row["calibrated"]:
        raise ValueError("installed comparison cannot use calibrated layouts")
    digest = sha256(profile).hexdigest()
    if (row["version"] != release["version"] or row["host_sha256"] != release["host_sha256"]
            or not row["worker"] or row["worker"] != release["plugins"].get(digest)):
        raise ValueError("host, profile or worker differs from archive")
    if row["descriptor"] != dict(json.loads(profile), max_sessions=4):
        raise ValueError("unexpected changes to the deployed profile")
    if row["loaded"] != dict(weights="BF16", kv_dtype="BF16", kv_bytes=bf16_kv_bytes(config, 4), page_tokens=16):
        raise ValueError("native weights or KV allocation differ from the reference")


def check_release(rows):
    """Reject reused measurements and mixed workloads, even across separate pairs."""
    if not rows:
        raise ValueError("empty release")
    first = rows[0]
    models = {}
    windows = []
    for row in rows:
        if (row["device"], row["version"]) != (first["device"], first["version"]):
            raise ValueError("device or native version changed")
        group = models.setdefault(row["model"], {})
        pair = (row["reference"], row["order"])
        if pair in group:
            raise ValueError("duplicate order")
        if group:
            other = next(iter(group.values()))
            if (row["worker"], row["schedule"]) != (other["worker"], other["schedule"]):
                raise ValueError("worker or schedule changed across references")
        group[pair] = row
        windows.extend(row["windows"])
    expected = {(ref, order) for ref in ("sglang", "vllm") for order in ("bf16", "bf16-reverse")}
    if any(set(group)!=expected for group in models.values()):
        raise ValueError("missing reference or order")
    windows.sort()
    if len(windows)!=2*len(rows) or any(end>start for (_,end),(start,_) in zip(windows,windows[1:])):
        raise ValueError("measurement windows overlap across release")
    return {name:sum(len(set(map(tuple, answers)))>1
                     for answers in zip(*(r["native_tokens"] for r in group.values()), strict=True))
            for name,group in models.items()}


def retain_answers(rows):
    """Every native run must retain the union of both references in both orders."""
    required = {}
    for row in rows:
        required.setdefault(row["model"], set()).update(row["required_ids"])
    passed = True
    for row in rows:
        lost = required[row["model"]].difference(row["solved_ids"])
        if lost:
            print(row["model"], row["reference"], row["order"], "lost across references", sorted(lost))
            passed = False
    return passed


def qualify(root, cases, seed, history=(), *, release=None, report=None):
    rows = []
    passed = True
    for directory, profile, sg_mib, vl_mib in cases:
        model = Path(directory)
        for ref, limit in (("sglang",sg_mib), ("vllm",vl_mib)):
            observed = []
            ok = compare(root/ref/model.name, model, "bf16", seed, sequence_profile=Path(profile),
                         budget=int(limit), isolate_first=True, engine_target=True, sglang=ref=="sglang",
                         completion_slack_pct=2 if release is None else None, check_order=True,
                         single_profile=release is None and ref=="vllm",
                         observations=observed)
            passed &= ok
            if release is not None:
                for row in observed:
                    verify_installed(row, release, Path(profile).read_bytes(),
                                     json.loads((model/"config.json").read_bytes()))
            rows.extend(dict(row, model=model.name, reference=ref, budget_mib=int(limit)) for row in observed)
    drift = check_release(rows)
    passed &= retain_answers(rows)
    print("Model, reference, order, prefill/decode/overall gains %, peak MiB and correct (native/reference), lost")
    for r in rows:
        print(r["model"], r["reference"], r["order"], [round(g,2) for g in r["gains"]],
              [p/2**20 for p in reversed(r["peaks"])], r["correct"][::-1], r["lost"])
    print("Native rows differing across budgets or orders", drift)
    print("Both references passed for all supplied cases", passed)
    if history:
        paths = {Path(m).name:(Path(m),Path(profile)) for m,profile,_,_ in cases}
        for name, ref, prior, old_seed in history:
            if ref not in ("sglang", "vllm") or name not in paths:
                raise ValueError("historical reference must match a supplied case")
            model, profile = paths[name]
            for deployment in ("sglang", "vllm"):
                passed &= audit(root/deployment/name, Path(prior), model, profile, ref, int(old_seed),
                                deployment=deployment)
        print("Release including historical answers", passed)
    if report is not None:
        compact = [{k: v for k, v in row.items() if k not in ("native_tokens", "descriptor")} for row in rows]
        report.write_text(json.dumps(dict(release=release, seed=seed, drift=drift,
                                          comparisons=compact, passed=passed), indent=2, allow_nan=False)+"\n")
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("MODEL", "PROFILE", "SGLANG_MIB", "VLLM_MIB"))
    parser.add_argument("--history", nargs=4, action="append", default=[],
                        metavar=("MODEL_NAME", "REFERENCE", "PRIOR_DIRECTORY", "PRIOR_SEED"))
    parser.add_argument("--archive", type=Path, help="verify a stock installed release without offline calibration")
    parser.add_argument("--report", type=Path, help="write per-order rates, peaks and quality results")
    args = parser.parse_args()
    raise SystemExit(0 if qualify(args.root, args.case, args.seed, args.history,
                                  release=inventory(args.archive) if args.archive else None, report=args.report) else 1)
