"""Combine the current DDIM sample with an existing fixture's three compiled NPU steps."""

import argparse
import ast
from pathlib import Path
from pprint import pformat
import shutil

from tests.harness.service import ROOT


def declaration(source):
    return next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("MUXRT_MODEL", "EDGE_MODEL")
    )


def stage(compiled, destination, *, bounded_turn=False):
    example = ROOT / "src/products/muxrt/examples/latent_denoiser"
    source = example / "muxrt_model.py"
    target = declaration(source.read_text())
    original = next(
        p
        for p in (compiled / "muxrt_model.py", compiled / "edge_model.py")
        if p.is_file()
    )
    npu = declaration(original.read_text())["targets"]["intel-npu"]
    assert (compiled / "weights.bin").read_bytes() == (
        example / "weights.bin"
    ).read_bytes()
    files = [npu["provider_options"]["graphs"][str(i)]["blob"] for i in range(3)]
    contract = dict(name="ddim.step", version=1, attributes={"latent": "xy-f32"})
    npu["stage_composition"] = dict(
        stages={"denoise": {"step": dict(requires=contract, provider="compiled-ddim")}},
        providers={"compiled-ddim": dict(offers=contract, devices=["npu"])},
    )
    if bounded_turn:
        name = "muxrt.committed-turn"
        turn = dict(name=name, version=1)
        composition = npu["stage_composition"]
        composition["stages"]["denoise"]["turn"] = dict(provider=name, requires=turn)
        composition["providers"][name] = dict(offers=turn, devices=["npu"])
        npu["stage_entrypoints"] = {name: dict(source="installed", entrypoint="runtime.cooperation:bind_turn")}
    target["targets"]["cuda"]["files"] = ["cuda_model.py", "weights.bin"]
    target["targets"]["intel-npu"] = dict(npu, files=files)
    target["files"] += ["cuda_model.py", *files]
    destination.mkdir()
    for name in files:
        shutil.copyfile(compiled / name, destination / name)
    shutil.copyfile(source, destination / "cuda_model.py")
    shutil.copyfile(example / "weights.bin", destination / "weights.bin")
    runner = ROOT / "tests/fixtures/npu_denoiser/sampler.py"
    (destination / "muxrt_model.py").write_text(
        "MUXRT_MODEL = " + pformat(target) + "\n" + runner.read_text()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bounded-turn", action="store_true")
    args = parser.parse_args()
    stage(args.compiled, args.destination, bounded_turn=args.bounded_turn)
