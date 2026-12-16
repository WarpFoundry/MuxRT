"""Check one installed Qwen3 descriptor with BF16, NVFP4 and a smaller model."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(plugin, bf16, fp4, small, folder):
    installed = plugin/"plugin.json"
    descriptor = json.loads(installed.read_text())
    assert descriptor["bf16_reduction"] == "auto"

    def inspect(model, policy, error=None, env=None, context=None, sessions=None, description=False, **extra):
        profile = installed
        if policy != "auto" or context is not None or sessions is not None or extra:
            profile = folder/"plugin.json"
            config = dict(descriptor, **extra)
            if sessions is not None:
                config["max_sessions"] = sessions
            if context is not None:
                config["context_tokens"] = context
            if policy is None:
                del config["bf16_reduction"]
            else:
                config["bf16_reduction"] = policy
            profile.write_text(json.dumps(config))
        result = subprocess.run([plugin/"worker", "--inspect", model, profile],
                                capture_output=True, text=True, env=env)
        if error:
            assert result.returncode and error in result.stderr, result
            return
        result.check_returncode()
        data = json.loads(result.stdout)
        return data if description else data["target"]

    for model in (bf16, fp4, small):
        original = inspect(model, "auto")
        assert original == inspect(model, "auto", context=1024)
        assert original == inspect(model, "auto", sessions=2)
        wide = inspect(model, "auto", sessions=4)
        assert wide["max_sessions"] == wide["step_batch"]["generate"] == 4
        assert wide["chunk"] == 1024 and wide["resident_mib"]["$device"] > original["resident_mib"]["$device"]
        previous = original["resident_mib"]["$device"]
        for size in (2048, 4096):
            target = inspect(model, "auto", context=size)
            assert target["context"] == size and target["chunk"] == 1024
            assert target["resident_mib"]["$device"] > previous
            previous = target["resident_mib"]["$device"]
    inspect(bf16, "auto", "max_sessions must be 2 or 4", sessions=3)
    inspect(bf16, "auto", "extended context requires", context=3072)

    full = inspect(bf16, "auto")
    assert full["worker_options"]["bf16_reduction"] == "full"
    assert full == inspect(bf16, "full")
    striped = inspect(bf16, "full", bf16_post_norm="striped")
    assert full["worker_options"]["bf16_post_norm"] == "grouped"
    assert inspect(bf16, "auto", bf16_post_norm="grouped") == full
    assert striped["worker_options"]["bf16_post_norm"] == "striped"
    striped["worker_options"]["bf16_post_norm"] = "grouped"
    assert striped == full
    inspect(bf16, "auto", "expected bf16_post_norm", bf16_post_norm="unknown")
    inspect(bf16, None, "post norm requires", bf16_post_norm="striped")
    for model in (fp4, small):
        inspect(model, "auto", "post norm requires", bf16_post_norm="striped")
    inspect(fp4, "auto", "opening limit requires", sessions=4, bf16_opening_limit=256)
    inspect(small, "auto", "opening limit requires", bf16_opening_limit=256)
    inspect(small, "auto", "invalid model dimension", sessions=4, bf16_opening_limit=1025)
    base = inspect(small, "auto", sessions=4)
    for limit in (512, 768, 1024):
        wide = inspect(small, "auto", sessions=4, bf16_opening_limit=limit)
        assert wide["open_batch_expand"]["generate"]["max_items"] == limit
        assert wide["chunk"] == base["chunk"] == 1024
        # Two spans already fit. Additional rows need residual, attention,
        # gate/up and input coordinates, without growing the KV allocation.
        delta = (limit*4-2048)*(4*(1024+2048+3072)+12)
        extra = wide["resident_mib"]["$device"]-base["resident_mib"]["$device"]
        assert delta//2**20 <= extra <= (delta+2**20-1)//2**20
    inspect(bf16, "auto", "opening limit requires", bf16_opening_limit=256)
    inspect(bf16, "auto", "invalid model dimension", sessions=4, bf16_opening_limit=257)
    inspect(bf16, "auto", "opening limit must", sessions=4, bf16_opening_limit=1)
    standard = inspect(bf16, "auto", sessions=4)
    for limit in (2, 128, 192, 256):
        custom = inspect(bf16, "auto", sessions=4, bf16_opening_limit=limit)
        rule = custom["open_batch_expand"]["generate"]
        assert rule["max_items"] == limit
        rule["max_items"] = 128
        assert custom == standard
    extra = full["worker_options"]["muxrt_resident_layouts"].pop()
    assert extra == dict(id="projection-cache-36", extra_mib=5252, requires=["sm_120"])
    offers = full["worker_options"]["muxrt_resident_layouts"]
    assert len(offers) == 36
    assert all(item["id"] == f"gate-cache-{i}" and item.get("intermediate", False) == (i not in (18, 36))
               for i, item in enumerate(offers, 1))
    offers[:] = [item for item in offers if not item.get("intermediate")]
    del full["worker_options"]["bf16_post_norm"]
    del full["worker_options"]["bf16_reduction"]
    assert full == inspect(bf16, None)
    compact = inspect(small, "auto")
    assert compact["worker_options"]["bf16_reduction"] == "full"
    assert compact == inspect(small, "full")
    for model, original in ((small, compact), (bf16, standard)):
        encoded = inspect(model, "auto", sessions=original["max_sessions"], bf16_compact_vocab=True)
        assert encoded["worker_options"]["bf16_vocab_bytes"] > 0
        assert encoded["resident_mib"]["$device"] < original["resident_mib"]["$device"]
    inspect(small, None, "compact vocabulary requires", bf16_compact_vocab=True)
    inspect(fp4, "auto", "compact vocabulary requires", bf16_compact_vocab=True)
    single = inspect(small, "auto", bf16_single_copy=True)
    packed = inspect(small, "auto", sessions=4, bf16_single_copy=True)
    assert packed["open_batch_expand"]["generate"]["max_items"] == 1024
    assert packed["open_batch_work"]["generate"] == dict(pointer="/input_ids", limit=2048, padded=False)
    fixed = inspect(small, "auto", sessions=4, bf16_single_copy=True, bf16_opening_limit=128)
    assert "open_batch_work" not in fixed and "open_batch_work" not in single
    assert fixed["resident_mib"] == packed["resident_mib"]
    assert fixed["open_batch_expand"]["generate"]["max_items"] == 128
    assert single["worker_options"]["bf16_projection_bytes"] > 0
    assert "muxrt_resident_layouts" not in single["worker_options"]
    assert single["resident_mib"]["$device"] < compact["resident_mib"]["$device"]
    inspect(small, "auto", "prefill cache requires single-copy", bf16_prefill_cache=True, bf16_single_copy=False)
    inspect(small, "auto", "prefill cache requires single-copy", bf16_prefill_cache=True, bf16_pair_layers=1)
    views = inspect(small, "auto", bf16_single_copy=True, bf16_prefill_cache=True)
    offers = views["worker_options"].pop("muxrt_resident_layouts")
    assert views == single
    assert len(offers) == 28
    for depth, offer in enumerate(offers, 1):
        assert offer["id"] == f"prefill-attention-{depth}"
        assert offer["requires"] == ["sm_120"]
        assert offer.get("intermediate", False) == (depth < 28)
        assert offer["extra_mib"] == 12*depth
    inspect(small, "auto", "probe requires cache", bf16_prefill_probe_tokens=128)
    inspect(small, "auto", "probe requires cache", bf16_prefill_cache=True, bf16_prefill_probe_tokens=31)
    inspect(small, "auto", "invalid model dimension", bf16_prefill_cache=True, bf16_prefill_probe_tokens=513)
    measured = inspect(small, "auto", bf16_single_copy=True, bf16_prefill_cache=True,
                       bf16_prefill_probe_tokens=96)
    assert measured["worker_options"].pop("muxrt_resident_layouts") == [
        dict(offer, id=f"prefill-measured-96-{i}") for i, offer in enumerate(offers, 1)]
    assert measured == single
    inspect(small, "auto", "limit requires a measured probe", bf16_prefill_max_mib=512)
    def capped(limit):
        target = inspect(small, "auto", bf16_single_copy=True, bf16_prefill_cache=True,
                         bf16_prefill_probe_tokens=96, bf16_prefill_max_mib=limit)
        return target["worker_options"].get("muxrt_resident_layouts", [])
    assert not capped(11)
    assert [v["extra_mib"] for v in capped(35)] == [12, 24]
    extended = capped(361)
    assert [v["extra_mib"] for v in extended[:28]] == [12*i for i in range(1, 29)]
    assert extended[28:] == [
        {"id": f"prefill-measured-96-{size}mib", "extra_mib": size,
         "intermediate": True, "requires": ["sm_120"]} for size in range(338, 361, 2)]
    assert capped(4096)[-1]["extra_mib"] == 840
    both = inspect(small, "auto", bf16_single_copy=True, bf16_compact_vocab=True)
    assert both["resident_mib"]["$device"] < single["resident_mib"]["$device"]
    for model in (fp4, bf16):
        inspect(model, "auto", "single-copy projections require", bf16_single_copy=True)
    inspect(small, "auto", "single-copy projections require", bf16_single_copy=True, bf16_pair_layers=1)
    inspect(small, None, "single-copy projections require", bf16_single_copy=True)
    assert compact.pop("profile") == "resident"
    assert compact["worker_options"].pop("muxrt_smaller_profile") == "single-copy"
    auto = inspect(small, "auto", description=True)
    automatic = auto["alternative_targets"][0]["worker_options"].pop("muxrt_resident_layouts")
    assert all(v["calibration_only"] for v in automatic)
    assert automatic[0]["id"] == "prefill-measured-256-1"
    assert automatic[-1]["id"] == "prefill-measured-256-840mib"
    assert [v["extra_mib"] for v in automatic] == [v["extra_mib"] for v in capped(4096)]
    assert auto == inspect(small, "auto", description=True, bf16_prefill_cache=False)
    assert auto["alternative_targets"] == [dict(single, profile="single-copy", requires=["sm_120"])]
    cached = inspect(small, "auto", description=True, bf16_prefill_cache=True)
    assert cached["alternative_targets"][0]["worker_options"].pop("muxrt_resident_layouts") == offers
    assert cached == auto
    assert "alternative_targets" not in inspect(small, "auto", description=True, bf16_single_copy=False)
    assert "alternative_targets" not in inspect(small, "auto", description=True, bf16_pair_layers=14)
    assert compact["chunk"] == 1024
    choices = compact["worker_options"]["muxrt_resident_layouts"]
    assert len(choices) == 15
    for depth, offer in enumerate(choices, 14):
        assert offer["id"] == f"row-cache-{depth}"
        assert offer.get("intermediate", False) == (depth < 28)
        assert offer["requires"] == ["sm_120"]
        pinned = inspect(small, "auto", bf16_pair_layers=depth)
        assert "muxrt_resident_layouts" not in pinned["worker_options"]
        assert pinned["resident_mib"]["$device"] == compact["resident_mib"]["$device"] + offer["extra_mib"]
    choices[:] = choices[-1:]
    row, = choices
    assert row["id"] == "row-cache-28" and row["requires"] == ["sm_120"] and row["extra_mib"] > 0
    del compact["worker_options"]["bf16_reduction"]
    # The full row-cache path omits the 4 MiB cuBLAS workspace.
    compact["resident_mib"]["$device"] += 4
    assert compact == inspect(small, None)
    target = inspect(fp4, "auto")
    assert "bf16_reduction" not in target.get("worker_options", {})
    assert target == inspect(fp4, None)
    inspect(fp4, "full", "full reduction requires full-window BF16 weights")
    inspect(bf16, "unknown", "expected bf16_reduction")
    # Inspection needs symbol availability only. Abort if it calls any stub.
    symbols = ("cublasCreate_v2", "cublasDestroy_v2", "cublasSetStream_v2",
               "cublasSetWorkspace_v2", "cublasGemmEx")
    source = "#include <stdlib.h>\n"+"".join(f"void {s}(void) {{abort();}}\n" for s in symbols)
    subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", folder/"libcublas.so.13"],
                   input=source, text=True, check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(folder)+":"+os.environ.get("LD_LIBRARY_PATH", ""))
    assert inspect(small, "auto", env=env) == compact
    inspect(small, "full", "missing cublasSetMathMode", env)
    assert inspect(bf16, "auto", env=env) == full
    inspect(bf16, "full", "missing cublasSetMathMode", env)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plugin", "bf16", "fp4", "small"):
        parser.add_argument(name, type=Path)
    with TemporaryDirectory() as folder:
        verify(**vars(parser.parse_args()), folder=Path(folder))
