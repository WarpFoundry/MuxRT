"""Compare full and terminal BF16 workers, including slowdowns at each shape."""
from argparse import ArgumentParser
from pathlib import Path

from bf16_matrix import panel
from check_bf16_matrix import cells
from check_client_burst import measure_stream, read, verify
from staggered_panel import four_panel, identity, schedule_digest


def check(model, folders):
    cases = panel(model)
    expected = dict(identity(model), schedule=schedule_digest(cases))
    reports = [read(folder, model.name+"-muxrt") for folder in folders]
    for report in reports:
        verify(report, expected, "muxrt", "bf16")
    old, new = reports
    if old["worker"] == new["worker"] or any(old[k] != new[k] for k in ("layout", "plugin", "version")):
        raise ValueError("expected different workers and matching deployments")
    base, updated = [cells(cases, r["trials"]) for r in reports]
    print(model.name, "width length prefill% decode%")
    for key, (rates, _, tokens, _) in updated.items():
        if tokens != base[key][2]:
            raise ValueError(("changed continuations", key))
        print(*key, *(f"{100*(a/b-1):+.2f}" for a, b in zip(rates[:2], base[key][0][:2], strict=True)))
    for engine in (base, updated):
        long = [cost for (_, n), (_, costs, _, _) in engine.items() if n >= 256 for cost in costs]
        print("long prompt total prefill ms", sum(row[0] for row in long)/1e6)


def quality(model, candidate, residual):
    from check_bf16_residual import HOLD, SEEDS, audit
    if not audit(residual, model):
        raise ValueError("previous labeled comparison failed")
    reference = read(candidate, model.name+"-muxrt")
    for seed in (*SEEDS, HOLD):
        cases = four_panel(model, seed)
        expected = {k: reference[k] for k in ("gpu", "files")}
        expected.update(seed=seed, schedule=schedule_digest(cases))
        old = (read(residual/"hold", "bf16-muxrt") if seed == HOLD
               else read(residual, f"exact-{seed}"))
        new = read(candidate.parent/"quality", str(seed))
        for key in ("worker", "layout", "plugin", "version"):
            if new[key] != reference[key]:
                raise ValueError("labeled run differs from matrix deployment")
        for run in (old, new):
            verify(run, expected, "muxrt", "bf16")
        if measure_stream(cases, old["trials"])[2] != measure_stream(cases, new["trials"])[2]:
            raise ValueError(("changed labeled continuations", seed))
        print(seed, "all 64 labeled continuations unchanged")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folders", type=Path, nargs=2)
    parser.add_argument("--residual", type=Path, help="small GQA labeled comparison directory")
    args = parser.parse_args()
    check(args.model, args.folders)
    if args.residual:
        quality(args.model, args.folders[1], args.residual)
