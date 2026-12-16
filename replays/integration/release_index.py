"""Exercise hardware selection, integrity and explicit fallback with a local HTTP registry."""

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread

from tests.harness.service import ROOT


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(QuietHandler, directory=root)
        )
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/index.json"
        device = root / "device_plugin.py"
        device.write_text("""PLUGIN_ID='test'
DEVICE_ABI=1
def bind_package(queue, target, release):
 from pathlib import Path
 Path(__file__).with_name('unselected-bind').touch()
 raise ValueError('unselected test profile invoked its device binder')
def probe():
 return {'domains':{'cuda:test':4096},'compute':{'cuda:test':dict(ready=True,memory_domains=['cuda:test'],features=['test-arch'])}}
""")

        def package(name, feature, latency):
            folder = root / name
            folder.mkdir()
            (folder / "run").write_text("test program")
            spec = dict(
                abi=1,
                model="test-model",
                tasks=["probe"],
                files=["run"],
                targets={
                    "test": dict(
                        native_worker="run",
                        requires=[feature],
                        step_ms=latency,
                        resident_mib={"$device": 32},
                        work_mib={},
                        session_mib={},
                    )
                },
            )
            (folder / "muxrt_model.json").write_text(json.dumps(spec))
            return folder

        # The fastest compatible release exceeds the provider's physical pool
        # during loading. Both the catalog bridge and native SDK must skip it.
        oversized = package("oversized", "test-arch", 1)
        oversized_manifest = oversized / "muxrt_model.json"
        declaration = json.loads(oversized_manifest.read_text())
        declaration["targets"]["test"]["load_work_mib"] = {"$device": 4096}
        oversized_manifest.write_text(json.dumps(declaration))

        preferred = package("preferred", "test-arch", 2)
        manifest = preferred / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        target = spec["targets"]["test"]
        (preferred / "model.py").write_text("def load(context): return lambda task, data: data")
        spec["files"].append("model.py")
        optional = dict(target, profile="learned", step_ms=1, entrypoint="model:load",
                        files=["model.py"], plugin_warmups={"speculative_decoding": {}},
                        speculative_decoding={"source": "installed", "entrypoint": "optional_decoder:bind"})
        del optional["native_worker"]
        probe_cases = {"native-project": [{"rows": 4}, {"rows": 8}]}
        spec["targets"]["test"] = [dict(target, profile="plain", files=["run"], checkpoint_format="cache-\U0001f310",
                                        plugin_warmups={"native-project": {"rows": 1}}, plugin_warmup_cases=probe_cases),
                                   dict(target, profile="experimental", step_ms=3, files=["run"]),
                                   optional]
        manifest.write_text(json.dumps(spec))
        invalid_codec = package("native-codec-conflict", "test-arch", 1)
        invalid_path = invalid_codec / "muxrt_model.json"
        invalid_spec = json.loads(invalid_path.read_bytes())
        invalid_spec["model"] = "native-codec-conflict"
        invalid_spec["targets"]["test"]["result_encoder"] = "site_codec:encode"
        invalid_path.write_text(json.dumps(invalid_spec))
        slow = package("slow", "test-arch", 10)
        wrong = package("wrong", "other-arch", 1)
        bad_stage = package("unsupported-stage", "test-arch", 1)
        staged_manifest = bad_stage / "muxrt_model.json"
        staged = json.loads(staged_manifest.read_text())
        contract = dict(name="forward", version=1)
        staged["targets"]["test"]["stage_composition"] = dict(
            stages={"forward": {"kernel": dict(requires=contract, provider="native")}},
            providers={"native": dict(offers=contract, devices=["npu"])},
        )
        staged_manifest.write_text(json.dumps(staged))
        python_only = package("incompatible-python", "test-arch", 1)
        python_spec = json.loads(staged_manifest.read_text())
        python_target = python_spec["targets"]["test"]
        # This candidate matches the queue, but its kernel needs a missing input
        # stage. Both resolvers must skip it before consulting its interpreter.
        python_target["stage_composition"]["providers"]["native"].update(
            devices=["cuda"], requires_slots={"prepare": {"rows": dict(name="token-rows", version=1)}}
        )
        del python_target["native_worker"]
        python_target["entrypoint"] = "model:load"
        conflicting = json.loads(json.dumps(python_target))
        provider = conflicting["stage_composition"]["providers"]["native"]
        del provider["requires_slots"]
        provider["warmup"] = {"width": 4}
        conflicting["plugin_warmups"] = {"native": {"width": 8}}
        wrong_pool = json.loads(json.dumps(conflicting))
        del wrong_pool["plugin_warmups"]
        wrong_pool["stage_composition"]["providers"]["native"]["memory_backings"] = ["worker-fixed"]
        python_spec["targets"]["test"] = [dict(wrong_pool, profile="wrong-pool"),
                                          dict(python_target, profile="missing-input"),
                                          dict(conflicting, profile="conflicting-probe")]
        python_spec["files"] = ["model.py"]
        (python_only / "model.py").write_text("def load(context): raise AssertionError('incompatible target')")
        (python_only / "muxrt_model.json").write_text(json.dumps(python_spec))
        cmd = [
            sys.executable,
            ROOT / "src/products/muxrt/tools/publish_index.py",
            root,
            wrong,
            oversized,
            slow,
            preferred,
            bad_stage,
            python_only,
            invalid_codec,
        ]
        dep = root / "deployment.json"
        row = dict(
            model="test-model",
            device="cuda:test",
            release_index=url,
            fallback_package=str(slow),
        )

        def build(offline=False, success=True):
            dep.write_text(json.dumps(dict(models=[row], offline=offline)))
            proc = subprocess.run(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    "--deployment",
                    dep,
                    "--device-plugin",
                    device,
                ],
                capture_output=True,
                text=True,
                env=dict(os.environ, MUXRT_CACHE=str(root / "cache")),
            )
            assert (proc.returncode == 0) == success, (proc.stderr, proc.stdout)
            return json.loads(proc.stdout) if success else proc.stderr

        try:
            subprocess.run(cmd, check=True)
            online = build()
            (plan,) = online["plans"]
            assert plan["plugin_warmup_cases"] == probe_cases
            assert (
                plan["step_ms"] == 2
                and online["release_resolution"][plan["id"]]["route"] == "optimized"
            )
            # The SDK/CLI resolves the same original ABI 1 index with only native tools.
            tools = root / "bin"
            tools.mkdir()
            for program in ("timeout", "curl"):
                (tools / program).symlink_to(shutil.which(program))
            provider = tools / "inventory"
            fragment = {k: online[k] for k in ("compute_devices", "devices", "features")}
            provider.write_text("#!/bin/sh\nprintf '%s\\n' '" + json.dumps(fragment) + "'\n")
            provider.chmod(0o755)
            binary = os.getenv("MUXRT_BIN") or ROOT / "target/release/muxrt"
            # Record attempts to enter an optional runtime on the native-only host.
            attempted = root / "python-called"
            (tools / "python3").write_text(f"#!/bin/sh\n: > '{attempted}'\nexit 1\n")
            (tools / "python3").chmod(0o755)
            direct = subprocess.run([binary, "resolve", dep], check=True, text=True, capture_output=True,
                env=dict(os.environ, PATH=str(tools), MUXRT_CACHE=str(root / "cache"),
                         MUXRT_DEVICE_INVENTORY=str(provider)))
            assert not attempted.exists(), "an incompatible stage invoked the optional Python adapter"
            native = json.loads(direct.stdout)["plans"][0]
            assert native["id"] == plan["id"] and native["fixed_memory"] == plan["fixed_memory"]
            # Compare with the independent catalog contract, including ASCII encoding of Unicode.
            sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
            from runtime.checkpoint_contract import checkpoint_codec
            assert native["options"]["input_snapshot_codec"] == checkpoint_codec(
                native, "cache-\U0001f310"
            )
            row.pop("fallback_package")
            row["model"] = "native-codec-conflict"
            rejection = build(success=False)
            assert "result_encoder requires a Python worker" in rejection, rejection
            row["model"] = "test-model"
            row["profile"] = "wrong-pool"
            rejection = build(success=False)
            assert all(part in rejection for part in ("forward.kernel", "native", "cuda-async-pool")), rejection
            row["fallback_package"] = str(slow)
            # Users can pin a profile even if another was ranked faster.
            row["profile"] = "learned"
            row["worker_python"] = "envs/optimized/bin/python"
            selected = build()
            (learned,) = selected["plans"]
            assert selected["plugins"][learned["plugin"]]["program"] == str(root / row["worker_python"])
            assert learned["profile"] == "learned" and learned["step_ms"] == 1
            row["profile"] = "experimental"
            selected = build()
            (explicit,) = selected["plans"]
            assert selected["plugins"][explicit["plugin"]]["program"] == "@release/run"
            del row["worker_python"]
            assert explicit["profile"] == "experimental" and explicit["step_ms"] == 3
            rejected = build(offline=True, success=False)
            assert "incompatible fallback package" in rejected, rejected
            cloud_row = row.copy()
            row.clear()
            row.update(path=str(preferred), device="cuda:test", profile="plain")
            marker = root / "unselected-bind"
            unused = dict(target, profile="unused", provider_options={})
            spec["targets"]["test"].append(unused)
            manifest.write_text(json.dumps(spec))
            (plain,) = build()["plans"]
            assert not marker.exists(), "local profile selection ran an unrelated device binder"
            spec["targets"]["test"].pop()
            manifest.write_text(json.dumps(spec))
            assert plain["profile"] == "plain"
            del row["profile"]
            assert {p["profile"] for p in build()["plans"]} == {"plain", "experimental"}
            row["profile"] = "unknown"
            assert "no eligible deployment" in build(success=False)
            row.clear()
            row.update(cloud_row)
            del row["profile"]
            cached = build(True)
            assert (
                next(iter(cached["release_resolution"].values()))["route"] == "fallback"
            )
            row["revision"] = "1" * 64
            assert "no compatible optimized release" in build(success=False)
            del row["revision"]
            idx = json.loads((root / "index.json").read_text())
            idx["releases"][1]["objects"]["run"]["sha256"] = "0" * 64
            (root / "index.json").write_text(json.dumps(idx))
            assert "digest mismatch" in build(success=False)
            subprocess.run(cmd[:3] + [wrong], check=True)
            assert (
                next(iter(build()["release_resolution"].values()))["route"]
                == "fallback"
            )
            row["fallback_package"] = str(bad_stage)
            rejection = build(success=False)
            assert all(part in rejection for part in (
                "incompatible fallback package", "forward.kernel", "native", "cuda:test"
            )), rejection
            fallback_spec = json.loads(staged_manifest.read_text())
            native_target = fallback_spec["targets"]["test"]
            valid = dict(native_target, profile="compatible", step_ms=4)
            del valid["stage_composition"]
            fallback_spec["targets"]["test"] = [dict(native_target, profile="faster"), valid]
            staged_manifest.write_text(json.dumps(fallback_spec))
            (fallback,) = build()["plans"]
            assert fallback["profile"] == "compatible" and fallback["options"]["muxrt_resolution"]["route"] == "fallback"
            fallback_spec["targets"]["test"].append(unused)
            staged_manifest.write_text(json.dumps(fallback_spec))
            row["profile"] = "compatible"
            (fallback,) = build()["plans"]
            assert fallback["profile"] == "compatible"
            assert not marker.exists(), "fallback profile selection ran an unrelated device binder"
            del row["profile"]
            staged_manifest.write_text(json.dumps(staged))
            del row["fallback_package"]
            assert "no compatible optimized release" in build(success=False)
            # A later index may drop a variant that is still verified and installed locally.
            subprocess.run(cmd, check=True)
            candidate = build()["plans"][0]
            store = root / "cache/objects"
            store.mkdir()
            for item in candidate["release"].values():
                mode = "x" if item.get("executable") else "r"
                digest = item["sha256"]
                os.link(root / "objects" / digest, store / f"{digest}-{mode}")
            subprocess.run(cmd[:3] + [wrong], check=True)
            retained = build()["plans"][0]
            assert retained["id"] == candidate["id"]
            assert (
                retained["options"]["muxrt_resolution"]["reason"]
                == "cached_compatible_release"
            )
            # Remove a required role. Neither an incomplete cached package nor a network fetch is eligible.
            (store / (candidate["release"]["run"]["sha256"] + "-x")).unlink()
            assert "no compatible optimized release" in build(success=False)

            # A replacement owns its graph format even when its provider ID matches a builtin.
            device.write_text("""PLUGIN_ID='intel-npu'
DEVICE_ABI=1
def probe():
    return {'domains':{}, 'compute':{'npu:test':dict(ready=True, memory_domains=['cpu:0'], features=[])}}
def bind_package(queue, target, release):
    return 'external-graph', {'program':'/bin/false'}, {'bound_blob':target['provider_options']['blob']}
""")
            spec = dict(abi=1, model="replacement-test", tasks=["probe"], files=["run"],
                        targets={"intel-npu": dict(provider_options={"blob": "run"}, max_sessions=2,
                                                   resident_mib={"cpu:0": 8}, work_mib={}, session_mib={})})
            (preferred / "muxrt_model.json").write_text(json.dumps(spec))
            subprocess.run(cmd[:3] + [preferred], check=True)
            row.clear()
            row.update(model="replacement-test", release_index=url, device="npu:test")
            replaced = build()
            (bound,) = replaced["plans"]
            assert bound["plugin"] == "external-graph" and bound["options"]["bound_blob"] == "run"

            # The installed SDK and service share this direct deployment loader.
            reported = {key: replaced[key] for key in ("compute_devices", "devices", "features")}
            alias = root / "current-provider.py"
            alias.symlink_to(device)
            reported["provider_overrides"] = {"intel-npu": str(alias)}
            provider.write_text(f"#!{sys.executable}\nprint({json.dumps(reported)!r})\n")
            dep.write_text(json.dumps(dict(models=[row], step_slice_ms=42)))
            resolved = subprocess.check_output(
                [binary, "resolve", dep], text=True,
                env=dict(os.environ, MUXRT_DEVICE_INVENTORY=str(provider), MUXRT_CACHE=str(root / "cache")),
            )
            assert json.loads(resolved)["step_slice_ms"] == 42
            (direct_plan,) = json.loads(resolved)["plans"]
            assert (direct_plan["plugin"], direct_plan["options"]) == (bound["plugin"], bound["options"])

            # Adding a local package must preserve the indexed target's site inventory.
            local = root / "local-only"
            local.mkdir()
            (local / "run").write_bytes((preferred / "run").read_bytes())
            (local / "muxrt_model.json").write_text(json.dumps(dict(spec, model="local-only")))
            mixed = root / "mixed.json"
            mixed.write_text(json.dumps(dict(models=[row, dict(path="local-only", device="npu:test")], step_slice_ms=19)))
            unrelated = dict(ready=True, provider="other", device_class="gpu", memory_domains=["cpu:0"])
            reported["compute_devices"]["gpu:other"] = unrelated
            reported["provider_overrides"]["other"] = str(root / "unused-entry.py")
            provider.write_text(f"#!{sys.executable}\nprint({json.dumps(reported)!r})\n")
            host_env = dict(os.environ, MUXRT_DEVICE_INVENTORY=str(provider), MUXRT_CACHE=str(root / "cache"),
                            MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"), MUXRT_BIN=str(binary))
            result = json.loads(subprocess.check_output([binary, "resolve", mixed], env=host_env))
            assert result["step_slice_ms"] == 19
            assert result["compute_devices"] == reported["compute_devices"]
            plans = {p["model"]: p for p in result["plans"]}
            assert set(plans) == {"replacement-test", "local-only"}
            for plan in plans.values():
                assert plan["compute"] == ["npu:test"] and plan["plugin"] == "external-graph", plan
                assert plan["options"]["bound_blob"] == "run"
            assert plans["replacement-test"]["id"] == direct_plan["id"]

            # The provider owns its physical queue names. Class and exact placement
            # must preserve the same fixed envelope on local and indexed releases.
            original = device.read_text()
            for kind, selectors in (("npu", ("npu", "tile:42")), ("gpu", (None,))):
                device.write_text(original.replace("'npu:test':dict(", f"'tile:42':dict(device_class='{kind}', "))
                for selector in selectors:
                    for source in (dict(model="replacement-test", release_index=url), dict(path=str(preferred))):
                        row.clear()
                        row.update(source, max_sessions=2, outside_pool_mib=77)
                        if selector is not None:
                            row["device"] = selector
                        (plan,) = build()["plans"]
                        assert plan["compute"] == ["tile:42"] and plan["plugin"] == "external-graph", plan
                        assert plan["max_sessions"] == 2 and plan["fixed_memory"] == {"outside_pool_mib": 77}
                row["device"] = "gpu" if kind == "npu" else "npu"
                assert "no eligible" in build(success=False)

        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    run()
