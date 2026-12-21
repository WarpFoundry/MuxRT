"""Audit a single-host BF16 release across both references and both launch orders."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tarfile

from vllm_runtime import bf16_kv_bytes

from check_client_burst import compare, read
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


def verify_installed(row, release, profile, config, *, calibrated=False):
    if row["calibrated"] is not calibrated:
        raise ValueError("installed comparison calibration mode mismatch")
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


def check_calibration(receipt, row, profile, budget, seed, schedule):
    from profile_layouts import PREPARE_SEED
    expected = dict(seed=PREPARE_SEED, schedule=schedule, budget_mib=budget,
                    host_sha256=row["host_sha256"], worker_sha256=row["worker"],
                    profile_sha256=sha256(profile).hexdigest())
    if receipt.get("replay") != expected or seed == PREPARE_SEED:
        raise ValueError("mismatched calibration inputs or reused evaluation seed")


def prompt_ids(panel):
    return {tuple(ids) for batch in panel for ids, _ in batch}


def verify_frozen(previous, current, model, profile, evaluation):
    from profile_layouts import sequence_groups, schedule_digest
    if read(previous, "calibration") != read(current, "calibration"):
        raise ValueError("calibration changed on held-out panel")
    old = read(previous, "bf16-muxrt")
    new = read(current, "bf16-muxrt")
    prior, _ = sequence_groups(model, profile, old["seed"])
    if old["schedule"] != schedule_digest(prior) or prompt_ids(prior) & prompt_ids(evaluation):
        raise ValueError("invalid or overlapping holdout panel")
    for key in ("profile", "layout", "layout_timing", "resident_mib", "native_limit_mib",
                "host_sha256", "worker", "loaded", "files", "gpu", "descriptor"):
        if old[key] != new[key]:
            raise ValueError(f"deployment changed on held-out panel: {key}")


def qualify(root, cases, seed, history=(), *, release=None, report=None, calibrated=False,
            prefer_memory=False, frozen_from=None, single_profile_cases=()):
    singles = {tuple(pair) for pair in single_profile_cases}
    if singles and not calibrated:
        raise ValueError("single-profile cases require a calibrated archive")
    if singles - {(Path(m).name, ref) for m, *_ in cases for ref in ("sglang", "vllm")}:
        raise ValueError("single-profile comparison must match a supplied case")
    if frozen_from is not None and not calibrated:
        raise ValueError("frozen deployment check requires a calibrated archive")
    if prefer_memory and not calibrated:
        raise ValueError("memory preference requires a calibrated archive")
    if calibrated and release is None:
        raise ValueError("calibrated archive requires inventory")
    rows = []
    passed = True
    for directory, profile, sg_mib, vl_mib in cases:
        model = Path(directory)
        if calibrated:
            from profile_layouts import PREPARE_SEED, sequence_groups, schedule_digest
            jobs = sequence_groups(model, Path(profile), PREPARE_SEED)[0][0]
            schedule = schedule_digest([jobs])
            evaluation, _ = sequence_groups(model, Path(profile), seed)
            if prompt_ids([jobs]) & prompt_ids(evaluation):
                raise ValueError("calibration prompts reused in evaluation")
        for ref, limit in (("sglang",sg_mib), ("vllm",vl_mib)):
            if frozen_from is not None:
                verify_frozen(frozen_from/ref/model.name, root/ref/model.name, model, Path(profile), evaluation)
            observed = []
            ok = compare(root/ref/model.name, model, "bf16", seed, sequence_profile=Path(profile),
                         budget=int(limit), isolate_first=True, engine_target=True, sglang=ref=="sglang",
                         completion_slack_pct=2 if release is None or calibrated else None, check_order=True,
                         single_profile=(release is None and ref=="vllm") or (model.name, ref) in singles,
                         observations=observed, prefer_memory=prefer_memory)
            passed &= ok
            if release is not None:
                for row in observed:
                    verify_installed(row, release, Path(profile).read_bytes(),
                                     json.loads((model/"config.json").read_bytes()), calibrated=calibrated)
                    if calibrated:
                        check_calibration(read(root/ref/model.name, "calibration"), row, Path(profile).read_bytes(),
                                          int(limit), seed, schedule)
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
                                          comparisons=compact, passed=passed, prefer_memory=prefer_memory,
                                          single_profile_cases=sorted(singles)), indent=2, allow_nan=False)+"\n")
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("MODEL", "PROFILE", "SGLANG_MIB", "VLLM_MIB"))
    parser.add_argument("--single-profile-case", nargs=2, action="append", default=[],
                        metavar=("MODEL_NAME", "REFERENCE"),
                        help="expect calibration within one profile for this budget-constrained pair")
    parser.add_argument("--history", nargs=4, action="append", default=[],
                        metavar=("MODEL_NAME", "REFERENCE", "PRIOR_DIRECTORY", "PRIOR_SEED"))
    archives = parser.add_mutually_exclusive_group()
    archives.add_argument("--calibrated-archive", type=Path,
                          help="verify stock archive with independently calibrated profile comparisons")
    archives.add_argument("--archive", type=Path, help="verify a stock installed release without offline calibration")
    parser.add_argument("--prefer-memory", action="store_true", help="check lowest resident charge within 2%")
    parser.add_argument("--frozen-from", type=Path, help="require unchanged calibration and disjoint prompts")
    parser.add_argument("--report", type=Path, help="write per-order rates, peaks and quality results")
    args = parser.parse_args()
    archive = args.archive or args.calibrated_archive
    raise SystemExit(0 if qualify(args.root, args.case, args.seed, args.history,
                                  release=inventory(archive) if archive else None, report=args.report,
                                  calibrated=args.calibrated_archive is not None, prefer_memory=args.prefer_memory,
                                  frozen_from=args.frozen_from, single_profile_cases=args.single_profile_case) else 1)
