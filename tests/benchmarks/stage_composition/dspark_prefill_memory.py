"""Measure live and peak bytes in the fixed CUDA pool at speculative decoding boundaries."""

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


def replay(binary, deployment, prompts, tokens=2):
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
    if tokens > 2:
        # Measure retained bytes at every suspension using identical one-round turns.
        decoder["options"]["rounds_per_step"] = 1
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
                expected = row["token_ids"][0][:tokens]
                if len(expected) != tokens:
                    raise ValueError(f"{row['id']}: reference does not cover {tokens} tokens")
                result = call(sock, dict(id=str(row["id"]), plan=plan, task="spec-generate", trace=True,
                                         input=dict(input_ids=ids, max_new_tokens=tokens, temperature=0, stop_ids=[])))
                assert result.get("ok", {}).get("token_ids") == expected, result
                events = result["trace"]
                phases = [e["phase"] for e in events]
                assert phases[0] == "prefill" and all(phase == "verify" for phase in phases[1:])
                sizes = [{k: e["resources"][k] for k in ("allocated_before", "allocated_after", "peak_allocated")}
                         for e in events]
                if tokens == 2:
                    assert phases == ["prefill", "verify"]
                    turns = dict(zip(phases, sizes, strict=True))
                else:
                    turns = [dict(phase=e["phase"], work=e["work"], **size)
                             for e, size in zip(events, sizes, strict=True)]
                    assert sum(t["work"]["count"] for t in turns[1:]) == tokens - 1
                samples.append(dict(prompt=row["id"], length=len(ids), turns=turns))
            return dict(worker=activation, controller_sha256=digest, rows=samples)


if __name__ == "__main__":
    import argparse
    import gzip
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "baseline", "candidate", "reference", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--tokens", type=int, default=2,
                        help="at larger caps record every single-round suspension in order")
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("at least two tokens are required to measure verification")
    with gzip.open(args.reference, "rt") as stream:
        prompts = {row["id"]: row for row in map(json.loads, stream)}
    runs = {name: replay(args.binary.resolve(), getattr(args, name), prompts.values(), args.tokens)
            for name in ("baseline", "candidate")}
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
