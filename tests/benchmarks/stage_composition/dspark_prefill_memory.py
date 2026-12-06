"""Measure live and peak bytes in the fixed CUDA pool during a two-token service request."""

from pathlib import Path


def bind(target, context, options):
    """Qualification-only wrapper copied into each measured decoder release."""
    import torch
    from cuda.bindings import driver, runtime
    from plugins.devices.cuda.fixed_pool import checked
    from .dspark import bind as bind_decoder

    runner = bind_decoder(target, context, options)
    advance = runner.step_with_budget
    pool = checked(runtime.cudaDeviceGetMemPool(0))
    attrs = runtime.cudaMemPoolAttr
    current = attrs.cudaMemPoolAttrUsedMemCurrent
    high = attrs.cudaMemPoolAttrUsedMemHigh

    def used(attr):
        return int(checked(runtime.cudaMemPoolGetAttribute(pool, attr)))

    def measured(session, budget_ms):
        torch.cuda.synchronize()
        before = used(current)
        checked(runtime.cudaMemPoolSetAttribute(pool, high, driver.cuuint64_t(0)))
        result = advance(session, budget_ms)
        torch.cuda.synchronize()
        result.setdefault("telemetry", {}).update(
            allocated_before=before, allocated_after=used(current), peak_allocated=used(high),
        )
        return result

    runner.step_with_budget = measured
    return runner


bind.requires_bound_target = True


def replay(binary, deployment, prompts):
    import json
    import os
    from tempfile import TemporaryDirectory
    from tests.benchmarks.stage_composition.panel import start_ready, worker_receipt
    from tests.benchmarks.stage_composition.release_files import write_release
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import measured_service

    config = json.loads(deployment.read_bytes())
    model, = config["models"]
    source = Path(model["path"])
    if not source.is_absolute():
        source = deployment.parent / source
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    target, = [t for t in manifest["targets"]["cuda"] if t.get("profile") == model["profile"]]
    decoder = target["speculative_decoding"]
    assert decoder.get("source", "package") == "package" and decoder["entrypoint"] == "dspark:bind"
    decoder["entrypoint"] = "turn_probe:bind"
    with TemporaryDirectory(dir=source.parent) as stage, TemporaryDirectory() as runtime_dir:
        instrumented = Path(stage) / "package"
        write_release(source, instrumented, manifest, target, {"turn_probe.py": Path(__file__)})
        model["path"] = str(instrumented.resolve())
        with measured_service(Path(runtime_dir), config, dict(os.environ), binary=binary) as (sock, digest):
            plan, = call(sock, {"instances": True})["instances"]
            activation = worker_receipt(start_ready(sock, plan))
            samples = []
            for row in prompts:
                ids = row["input_ids"][0]
                result = call(sock, dict(id=str(row["id"]), plan=plan, task="spec-generate", trace=True,
                                         input=dict(input_ids=ids, max_new_tokens=2, temperature=0, stop_ids=[])))
                assert result.get("ok", {}).get("token_ids") == row["token_ids"][0][:2], result
                events = result["trace"]
                assert [e["phase"] for e in events] == ["prefill", "verify"]
                turns = {e["phase"]: {k: e["resources"][k] for k in
                         ("allocated_before", "allocated_after", "peak_allocated")} for e in events}
                samples.append(dict(prompt=row["id"], length=len(ids), turns=turns))
            return dict(worker=activation, controller_sha256=digest, rows=samples)


if __name__ == "__main__":
    import argparse
    import gzip
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "baseline", "candidate", "reference", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with gzip.open(args.reference, "rt") as stream:
        prompts = {row["id"]: row for row in map(json.loads, stream)}
    runs = {name: replay(args.binary.resolve(), getattr(args, name), prompts.values())
            for name in ("baseline", "candidate")}
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
