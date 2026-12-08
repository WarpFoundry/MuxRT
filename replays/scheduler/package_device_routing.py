"""Run one content-addressed MNIST-12 revision on CUDA and Intel Level Zero."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from tests.harness.intel_npu import sha, tensor
from onnx import numpy_helper
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call
from tests.harness.service_relocation import wait_for


def shape_routing(
    root, catalog, env, request, gpu, npu, input_name, output_name, reference, busy
):
    # Make the fixed-graph target cheaper. Both requests leave device and plan selection to the service.
    config = dict(
        catalog,
        prewarm=[],
        plans=[dict(npu, load_ms=1, step_ms=1), dict(gpu, load_ms=5000)],
    )
    pointer = "/tensors/" + input_name.replace("~", "~0").replace("/", "~1") + "/shape"
    dtype = pointer.rsplit("/", 1)[0] + "/dtype"
    assert npu["input_equals"] == {pointer: [1, 1, 28, 28], dtype: "fp32"}
    assert npu["input_optional"] == [dtype]
    image = request["input"]["tensors"][input_name]
    paired = dict(
        request,
        id="two-images",
        input={
            "tensors": {
                input_name: {"shape": [2, 1, 28, 28], "values": image["values"] * 2}
            }
        },
    )
    with serve(root, config, env) as sock:
        rejected = call(sock, dict(paired, id="fixed-only", devices=npu["compute"]))
        assert pointer + " mismatch" in rejected.get("error", ""), rejected
        assert call(sock, {"resources": True})["owners"] == []
        first = call(sock, dict(request, id="auto-single"))
        assert first["plan"] == npu["id"], first
        before = int(busy.read_text())
        two = call(sock, paired)
        after = int(busy.read_text())
        assert two["plan"] == gpu["id"] and before == after, two
        scores = two["ok"]["tensors"][output_name]
        assert scores["shape"] == [2, 10]
        error = float(abs(np.array(scores["values"]).reshape(2, 10) - reference).max())
        assert error < 1e-4, error
        features_job = dict(request, id="features", task="image-features")
        assert "image-features" in gpu["tasks"] and "image-features" not in npu["tasks"]
        refused_task = call(
            sock, dict(features_job, id="fixed-task", devices=npu["compute"])
        )
        assert "no compatible plan for task image-features" in refused_task.get(
            "error", ""
        ), refused_task
        features_row = call(sock, features_job)
        assert features_row["plan"] == gpu["id"]
        features = np.array(features_row["ok"]["features"])
        with np.load(root / "mnist-12" / "weights.npz") as weights:
            projected = (
                features @ weights["Parameter193"].reshape(-1, 10)
                + weights["Parameter194"]
            )
        feature_error = float(abs(projected - reference).max())
        assert feature_error < 1e-4

        def direct_npu(job):
            return subprocess.run(
                [
                    ROOT / "target/release/examples/stream_input",
                    root / "catalog.json",
                    npu["id"],
                ],
                input=json.dumps(job) + "\n",
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )

        task_sdk = direct_npu(features_job)
        assert (
            task_sdk.returncode and "unsupported task image-features" in task_sdk.stderr
        )
        sdk = direct_npu(paired)
        assert sdk.returncode and pointer + " mismatch" in sdk.stderr, sdk
    return {
        "single_shape": image["shape"],
        "single_device": npu["compute"][0],
        "pair_shape": [2, 1, 28, 28],
        "pair_device": gpu["compute"][0],
        "pair_output_shape": scores["shape"],
        "pair_max_abs_vs_official": error,
        "npu_busy_delta_during_pair_us": after - before,
        "gpu_only_task": {
            "task": "image-features",
            "feature_shape": list(features.shape),
            "projected_logits_max_abs_vs_official": feature_error,
            "fixed_npu_refusal": refused_task["error"],
            "sdk_fixed_npu_refusal": task_sdk.stderr.strip(),
        },
        "cold_pinned_refusal": rejected["error"],
        "owners_after_refusal": [],
        "direct_sdk_pinned_refusal": sdk.stderr.strip(),
    }


def replay(folder, python):
    dataset = folder / "test_data_set_0"
    upstream = folder / "mnist-12.onnx"
    source = json.loads((ROOT / "replays/evidence/intel-npu/gpu-npu.json").read_text())
    assert sha(upstream) == source["upstream"]["mnist-12.onnx"]
    assert sha(folder / "mnist.blob") == source["graph_sha256"]
    inputs = tensor(dataset / "input_0.pb")
    expected = tensor(dataset / "output_0.pb")
    (output_name,) = expected
    reference = np.array(expected[output_name]["values"])
    request = {
        "id": "mnist",
        "model": "mnist-12",
        "task": "classify-image",
        "input": {"tensors": inputs},
        "trace": True,
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        package = root / "mnist-12"
        shutil.copytree(ROOT / "tests/fixtures/mnist12", package)
        # A co-located standalone manifest must not register an additional, unversioned plan.
        for name in ("mnist.blob", "intel-npu.json"):
            shutil.copyfile(folder / name, package / name)
        weights = onnx.load(upstream).graph.initializer
        np.savez(
            package / "weights.npz",
            **{w.name: numpy_helper.to_array(w) for w in weights},
        )
        env = dict(
            os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_POLICY="interactive"
        )
        args = [
            sys.executable,
            ROOT / "src/products/muxrt/tools/catalog.py",
            "--python",
            python,
            package,
            ROOT / "src/products/muxrt/examples/latent_denoiser",
        ]
        catalog = json.loads(subprocess.check_output(args, env=env))
        plans = [p for p in catalog["plans"] if p["model"] == "mnist-12"]
        assert len(plans) == 2, catalog
        gpu = next(p for p in plans if p["compute"][0].startswith("cuda:"))
        npu = next(p for p in plans if p["compute"][0].startswith("npu:"))
        assert (
            gpu["options"]["revision"] == npu["options"]["revision"]
            and gpu["release"] == npu["release"]
        )
        assert npu["options"]["blob"] == "@release/mnist.blob"
        assert npu["options"]["sha256"] == gpu["release"]["mnist.blob"]["sha256"]
        (gpu_device,) = gpu["compute"]
        (npu_device,) = npu["compute"]
        busy = (
            Path("/sys/bus/pci/devices")
            / npu_device.split(":", 1)[1]
            / "npu_busy_time_us"
        )
        revision = gpu["options"]["revision"]
        request["revision"] = revision
        variant = root / "gpu-variant"
        shutil.copytree(package, variant)
        entry = variant / "muxrt_model.py"
        entry.write_text(
            entry.read_text()
            .replace("0x8086:0xad1d", "0xffff:0xffff")
            .replace(
                '{"suite": "mnist-12-example0-logits-atol-1e-3", "score": 1.0}', "None"
            )
        )

        with np.load(variant / "weights.npz") as arrays:
            changed = dict(arrays)
        changed["Parameter194"][0, 0] += 1000
        np.savez(variant / "weights.npz", **changed)
        catalog = json.loads(subprocess.check_output([*args, variant], env=env))
        others = [
            p
            for p in catalog["plans"]
            if p["model"] == "mnist-12" and p["options"]["revision"] != revision
        ]
        (other,) = others
        assert other.get("quality") is None
        assert other["compute"] == [gpu_device]
        other_revision = other["options"]["revision"]
        diagnostic = catalog["device_probe_errors"][f"{npu_device}/{variant.name}"]
        assert "0xffff:0xffff" in diagnostic
        path = root / "sdk.json"
        path.write_text(json.dumps(catalog))
        sdk = {}
        for plan in (gpu, npu):
            before = int(busy.read_text())
            row = json.loads(
                subprocess.check_output(
                    [ROOT / "target/release/examples/stream_input", path, plan["id"]],
                    env=env,
                    input=json.dumps(request) + "\n",
                    text=True,
                    timeout=30,
                )
            )
            scores = row["ok"]["tensors"][output_name]
            values = np.array(scores["values"])
            assert (
                scores["shape"] == expected[output_name]["shape"]
                and values.shape == reference.shape
            )
            atol, rtol = (1e-4, 1e-5) if plan == gpu else (0.1, 0.02)
            np.testing.assert_allclose(values, reference, atol=atol, rtol=rtol)
            assert values.argmax() == reference.argmax()
            within_tolerance = float(np.mean(abs(values - reference) <= 1e-3))
            assert plan["quality"]["score"] == within_tolerance

            (device,) = plan["compute"]
            sdk[device] = {
                "scores": values.tolist(),
                "fraction_logits_within_1e_3": within_tolerance,
                "max_abs": float(abs(values - reference).max()),
                "atol": atol,
                "rtol": rtol,
            }
            if plan == npu:
                sdk[device]["busy_delta_us"] = int(busy.read_text()) - before
                assert sdk[device]["busy_delta_us"] > 0

        # Keep CUDA preferable by cost throughout the two unpinned requests. Only
        # its grantable workspace changes between them. Put the NPU first to rule out list order.
        assert npu["load_ms"] == 5000
        wrong_sdk = subprocess.run(
            [ROOT / "target/release/examples/stream_input", path, npu["id"]],
            input=json.dumps(dict(request, revision=other_revision)) + "\n",
            text=True,
            capture_output=True,
            check=False,
            env=env,
            timeout=30,
        )
        assert wrong_sdk.returncode and "plan cannot serve request" in wrong_sdk.stderr
        denoiser = next(p for p in catalog["plans"] if p["model"] == "latent-denoiser")
        catalog.update(prewarm=[gpu["id"]], plans=[other, npu, gpu, denoiser])
        catalog["devices"][gpu_device] = 801
        need = gpu["session_mib"][gpu_device] + gpu["work_mib"][gpu_device]
        with serve(root, catalog, env) as sock:
            wait_for(sock, gpu["id"], "ready")
            versions = call(sock, {"models": True})["revisions"]["mnist-12"]
            assert set(versions) == {revision, other_revision}
            before = call(sock, {"resources": True})["domains"][gpu_device]
            initial = call(sock, dict(request, id="auto-before"))
            assert (
                initial["plan"] == gpu["id"]
                and initial["ok"]["tensors"][output_name]["values"]
                == sdk[gpu_device]["scores"]
            )
            held = call(
                sock,
                {
                    "id": "held",
                    "plan": denoiser["id"],
                    "task": "guided-latent",
                    "input": {"noise": [0.1, 0.2]},
                },
            )
            assert held.get("partial") == {"completed_noise_steps": 1}, held
            resources = call(sock, {"resources": True})
            limited = resources["domains"][gpu_device]
            assert limited["grantable_mib"] < need <= before["grantable_mib"], (
                limited,
                before,
            )
            assert any(row.get("request") == "held" for row in resources["owners"])
            tick = int(busy.read_text())
            routed = call(sock, dict(request, id="auto-under-pressure"))
            delta = int(busy.read_text()) - tick
            assert delta > 0 and routed["plan"] == npu["id"], routed
            assert (
                routed["ok"]["tensors"][output_name]["values"]
                == sdk[npu_device]["scores"]
            )
            # Check an explicit device constraint cannot quietly select the other queue.
            pinned = call(sock, dict(request, id="only-npu", devices=[npu_device]))
            assert pinned["plan"] == npu["id"] and pinned["ok"] == routed["ok"]
            continued = call(
                sock,
                {
                    "append_input": "held",
                    "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
                },
            )
            assert "ok" in continued and continued["plan"] == denoiser["id"], continued
            denied = call(
                sock,
                dict(
                    request,
                    id="wrong-pair",
                    revision=other_revision,
                    devices=[npu_device],
                ),
            )
            assert "no compatible plan" in denied.get("error", ""), denied
            strict = dict(request, quality=gpu["quality"])
            refused_quality = call(
                sock, dict(strict, id="strict-npu", devices=[npu_device])
            )
            assert "no compatible plan" in refused_quality.get("error", ""), (
                refused_quality
            )
            strict_reply = call(sock, dict(strict, id="strict-auto"))
            assert (
                strict_reply["plan"] == gpu["id"]
                and strict_reply["ok"] == initial["ok"]
            )
            variant_reply = call(
                sock, dict(request, id="variant", revision=other_revision)
            )
            assert variant_reply["plan"] == other["id"], variant_reply
            variant_scores = variant_reply["ok"]["tensors"][output_name]["values"]
            assert np.argmax(variant_scores) == 0
        return {
            "model": "mnist-12",
            "revision": gpu["options"]["revision"],
            "onnx_sha256": sha(upstream),
            "graph_sha256": npu["options"]["sha256"],
            "input_sha256": sha(dataset / "input_0.pb"),
            "reference": reference.tolist(),
            "sdk": sdk,
            "predicted": int(reference.argmax()),
            "routing": {
                "initial": gpu_device,
                "under_pressure": npu_device,
                "npu_busy_delta_us": delta,
                "gpu_admission_mib": need,
                "before": before,
                "under_load": limited,
                "npu_cold_cost_hint_ms": npu["load_ms"],
                "active_gpu_session_completed": True,
                "pinned_npu_matches": True,
            },
            "shape_routing": shape_routing(
                root,
                catalog,
                env,
                request,
                gpu,
                npu,
                next(iter(inputs)),
                output_name,
                reference,
                busy,
            ),
            "incompatible_target": diagnostic,
            "other_revision": other_revision,
            "other_revision_label": int(np.argmax(variant_scores)),
            "revision_device_refusal": denied["error"],
            "sdk_wrong_revision_refused": True,
            "quality": {
                "suite": gpu["quality"]["suite"],
                "threshold": 1.0,
                "strict_route": gpu_device,
                "npu_refusal": refused_quality["error"],
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(replay(args.folder.resolve(), str(args.python.resolve())), indent=2)
        + "\n"
    )
