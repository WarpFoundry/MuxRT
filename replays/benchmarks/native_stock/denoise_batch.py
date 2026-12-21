"""Compare warm diffusion batches with a fixed number of admitted sessions."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from builders.graph.batch import digest, sha
from builders.graph.denoiser_batch import inspect_denoiser
from builders.graph.device import hardware
from replays.benchmarks.graph_batch import coverage, matched_packages, paired


def jobs(model, steps, trace=False, invalid=False):
    rows = [dict(id=str(i), model=model, task="diffuse", trace=trace,
                 input=dict(seed=42+i, steps=n, trace_tensors=trace)) for i, n in enumerate(steps)]
    if invalid:
        rows[1]["input"]["noise"] = [0]
    return b"".join((json.dumps(row)+"\n").encode() for row in rows)


def outputs(rows, size, steps):
    images = {r["id"]: r["ok"]["rgb"] for r in rows}
    if len(rows) != size or len(images) != size or any(len(images[str(i)]) != 3072 for i in range(size)):
        raise ValueError("missing image")
    return digest(images)


def diagnostic(cmd, env, model):
    steps = [4, 3, 1, 2]

    def run(invalid):
        data = subprocess.check_output(cmd, input=jobs(model, steps, True, invalid), timeout=120,
                                       env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"))
        return sorted(map(json.loads, data.splitlines()), key=lambda r: int(r["id"]))

    rows = run(False)
    gold = outputs(rows, len(steps), steps)
    manifest = json.loads((Path(cmd[-1]).parent/"package/muxrt_model.json").read_bytes())
    plan = manifest["targets"]["cuda"]["execution_plan"]
    nodes = plan["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
    kinds = {node["id"]: node["op"].split(".")[0] for node in nodes}
    peaks = dict.fromkeys(kinds, 0)
    for r, n in zip(rows, steps, strict=True):
        if [s["phase"] for s in r["trace"]] != ["denoise"]*n:
            raise ValueError("incorrect denoising steps")
        for step in r["trace"]:
            ops = step["resources"]["operators"]
            if [op["id"] for op in ops] != list(kinds):
                raise ValueError("operator trace does not cover the denoising phase")
            for op in ops:
                key = op["id"]
                peaks[key] = max(peaks[key], op.get("batch_requests", 0))
    for i, (r, peer) in enumerate(zip(rows, run(True), strict=True)):
        if peer["id"] != r["id"] or (peer.get("error") != "expected 3072 CHW noise values"
                                     if i == 1 else peer.get("ok") != r["ok"]):
            raise ValueError("failure isolation mismatch")
    return gold, dict(denoise=max(peaks.values())), coverage(kinds, peaks)


def matched_plans(folders):
    if len(folders) != 2:
        raise ValueError("expected exactly two denoising plans")
    identities, hashes, reservations, counts = [], [], [], []
    for folder in folders:
        width, info = inspect_denoiser(folder)
        hashes.append(info.pop("graph_sha256"))
        reservations.append(info.pop("session_mib"))
        package = folder/"package"
        manifest, plugin, config, scheduler = [
            json.loads((package/name).read_bytes()) for name in
            ("muxrt_model.json", "plugin.json", "config.json", "scheduler_config.json")]
        target = manifest["targets"]["cuda"]
        del target["session_mib"]["$device"]
        phase = target["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]
        counts.append(len(phase.pop("nodes")))
        graph = plugin["denoiser"]
        graph.pop("scratch_slots", None)
        for node in graph["nodes"]:
            node.pop("implementation", None)
        identities.append((width, info, digest([manifest, plugin, config, scheduler])))
    if identities[0] != identities[1] or hashes[0] == hashes[1]:
        raise ValueError("expected distinct plans on identical logical inputs and worker")
    width, info, logical = identities[0]
    return (width, width), dict(**info, task="diffuse-plan-comparison",
        logical_sha256=logical, plans_sha256=hashes, session_mib=reservations, physical_nodes=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-plans", action="store_true",
                      help="compare two physical plans for the same logical graph and binary")
    mode.add_argument("--compare-workers", action="store_true",
                        help="compare two binaries at the same width and admission limit")
    args = parser.parse_args()
    if args.compare_plans:
        widths, metadata = matched_plans(args.folders)
    else:
        widths, metadata = matched_packages(args.folders, inspect_denoiser, "diffuse", args.compare_workers)
    model = json.loads((args.folders[0]/"package/muxrt_model.json").read_bytes())["model"]
    commands = [[args.host, "run", f/"deploy.json"] for f in args.folders]
    env = dict(os.environ, MUXRT_POLICY="round-robin", PATH="/nonexistent")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    checks = [diagnostic(cmd, env, model) for cmd in commands]
    if len({h for h, _, _ in checks}) != 1 or any(
            not (shared["denoise"] == 0 if width == 1 else 2 <= shared["denoise"] <= width)
            for width, (_, shared, _) in zip(widths, checks, strict=True)):
        raise ValueError(f"image mismatch or missing grouped calls {checks}")
    trials = paired(commands, env, outputs, [
        (jobs(model, steps), len(steps), steps, dict(steps=steps))
        for steps in ([4, 3, 1, 2], [3, 3, 3, 3])])
    print(json.dumps(dict(**metadata, host_sha256=sha(args.host), hardware=hardware(args.host),
                          widths=widths, diagnostic_sha256=checks[0][0],
                          shared_requests=[d for _, d, _ in checks],
                          operator_widths=[c for _, _, c in checks], trials=trials), indent=2))


if __name__ == "__main__":
    main()
