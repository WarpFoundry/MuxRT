"""Audit a single-host BF16 release across both references and both launch orders."""
from argparse import ArgumentParser
from pathlib import Path

from check_client_burst import compare
from check_prior_answers import audit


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


def qualify(root, cases, seed, history=()):
    rows = []
    passed = True
    for directory, profile, sg_mib, vl_mib in cases:
        model = Path(directory)
        for ref, limit in (("sglang",sg_mib), ("vllm",vl_mib)):
            observed = []
            ok = compare(root/ref/model.name, model, "bf16", seed, sequence_profile=Path(profile),
                         budget=int(limit), isolate_first=True, engine_target=True, sglang=ref=="sglang",
                         completion_slack_pct=2, check_order=True, single_profile=ref=="vllm",
                         observations=observed)
            passed &= ok
            rows.extend(dict(row, model=model.name, reference=ref) for row in observed)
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
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("MODEL", "PROFILE", "SGLANG_MIB", "VLLM_MIB"))
    parser.add_argument("--history", nargs=4, action="append", default=[],
                        metavar=("MODEL_NAME", "REFERENCE", "PRIOR_DIRECTORY", "PRIOR_SEED"))
    args = parser.parse_args()
    raise SystemExit(0 if qualify(args.root, args.case, args.seed, args.history) else 1)
