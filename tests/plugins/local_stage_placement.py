"""Choose a physical queue after checking all selected stage providers."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.harness.service import ROOT
from tests.harness import binaries

DEVICE = """
PLUGIN_ID = "dual-queue"
DEVICE_ABI = 1

def probe():
    return {"compute": {
        key: {"ready": True, "features": ["vector"] if key == "cuda:b" else [], "memory_domains": ["cpu:0"]}
        for key in ("cuda:a", "cuda:b")
    }, "domains": {}}
"""


def trial():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        device = root / "device.py"
        device.write_text(DEVICE)
        (root / "model.py").write_text(
            "raise AssertionError('loaded during discovery')"
        )
        contract = dict(name="state", version=1)
        slot = dict(provider="local", requires=contract)
        provider = dict(offers=contract, devices=["cuda:b"])
        composition = dict(
            stages={
                "encode": {
                    "compute": slot,
                    "optional": dict(requires=contract, optional=True),
                }
            },
            providers={"local": provider},
        )
        target = dict(
            stage_composition=composition, resident_mib={}, work_mib={}, session_mib={}
        )
        manifest = dict(
            abi=1,
            tasks=["score"],
            files=["model.py"],
            entrypoint="model:load",
            targets={"dual-queue": target},
        )
        spec = root / "muxrt_model.json"
        spec.write_text(json.dumps(manifest))
        deployment = root / "deployment.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=".")])))
        cmd = [
            sys.executable,
            ROOT / "src/products/muxrt/tools/catalog.py",
            "--deployment",
            deployment,
            "--device-plugin",
            device,
        ]
        (plan,) = json.loads(subprocess.check_output(cmd))["plans"]
        assert plan["compute"] == ["cuda:b"], plan["compute"]
        deployment.write_text(
            json.dumps(dict(models=[dict(path=".", device="cuda:a")]))
        )
        fail = subprocess.run(cmd, text=True, capture_output=True)
        assert (
            fail.returncode
            and "encode.compute" in fail.stderr
            and "cuda:a" in fail.stderr
        )
        provider["devices"] = ["cuda"]
        spec.write_text(json.dumps(manifest))
        (plan,) = json.loads(subprocess.check_output(cmd))["plans"]
        assert plan["compute"] == ["cuda:a"]

        # Specializing one physical queue must not alter the next queue's declaration.
        composition["providers"]["vector"] = dict(offers=contract, devices=["cuda:b"])
        slot["variants"] = [dict(features=["vector"], provider="vector")]
        spec.write_text(json.dumps(manifest))
        deployment.write_text(json.dumps(dict(models=[
            dict(path=".", device="cuda:b"), dict(path=".", device="cuda:a")
        ])))
        plans = json.loads(subprocess.check_output(cmd))["plans"]
        assert len(plans) == 2
        for plan in plans:
            device_id, = plan["compute"]
            chosen = plan["stage_composition"]["stages"]["encode"]["compute"]
            assert "variants" not in chosen
            assert chosen["provider"] == ("vector" if device_id == "cuda:b" else "local")
            assert plan["requires"][device_id] == (["vector"] if device_id == "cuda:b" else [])
        del slot["variants"], composition["providers"]["vector"]

        # Two rows can own independent limits for one release. Distinct
        # selectors that resolve to the same concrete plan still conflict.
        profiles = [dict(target, profile=name) for name in ("small", "large")]
        spec.write_text(json.dumps(dict(manifest, targets={"dual-queue": profiles})))
        rows = [dict(path=".", device="cuda:a", profile="small", max_sessions=1),
                dict(path=".", device="cuda:a", profile="large", max_sessions=2),
                dict(path=".", device="cuda:b", profile="small", max_sessions=3)]
        deployment.write_text(json.dumps(dict(models=rows)))
        plans = json.loads(subprocess.check_output(cmd))["plans"]
        assert {(p["profile"], p["compute"][0], p["max_sessions"]) for p in plans} == {
            ("small", "cuda:a", 1), ("large", "cuda:a", 2), ("small", "cuda:b", 3)}
        # A catalog owns one content snapshot per package, across separate row placements.
        # A new build must still observe an updated file on disk.
        from types import SimpleNamespace
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
        import catalog
        from runtime.planning import release
        args = SimpleNamespace(models=[], deployment=deployment, device_plugin=[device], python=sys.executable)
        with patch.object(release, "_file_sha256", wraps=release._file_sha256) as read_digest:
            first = catalog.build(args)["plans"]
            assert read_digest.call_count == 1
            (root / "model.py").write_text("# changed model implementation")
            second = catalog.build(args)["plans"]
            assert read_digest.call_count == 2
        first[0]["release"]["model.py"]["source"] = "row-local"
        assert first[1]["release"]["model.py"]["source"] != "row-local"
        revisions = [{p["options"]["revision"] for p in group} for group in (first, second)]
        assert all(len(group) == 1 for group in revisions) and revisions[0] != revisions[1]
        assert {(p["compute"][0], p["profile"], p["max_sessions"]) for p in first} == {
            (p["compute"][0], p["profile"], p["max_sessions"]) for p in second}
        for extra, error in ((rows[0], "duplicate model deployment"),
                             (dict(rows[0], device="gpu"), "duplicate plan ID")):
            deployment.write_text(json.dumps(dict(models=[rows[0], extra])))
            fail = subprocess.run(cmd, capture_output=True, text=True)
            assert fail.returncode and error in fail.stderr, fail.stderr
        deployment.write_text(json.dumps(dict(models=[dict(path=".", device="cuda:a")])))

        # All local profiles are emitted together. One unusable profile would
        # otherwise make native catalog validation reject its healthy sibling.
        provider["offers"] = dict(contract, attributes={})
        wrong = json.loads(json.dumps(target))
        wrong["stage_composition"]["providers"]["local"]["offers"]["version"] = 2
        # Python compares True and 1 as equal. The native stage ABI requires a u32.
        boolean = json.loads(json.dumps(target))
        boolean["stage_composition"]["providers"]["local"]["offers"]["version"] = True
        malformed = json.loads(json.dumps(target))
        for endpoint in (malformed["stage_composition"]["stages"]["encode"]["compute"]["requires"],
                         malformed["stage_composition"]["providers"]["local"]["offers"]):
            endpoint["attributes"] = {"layout": ["packed"]}
        dormant = json.loads(json.dumps(target))
        dormant["stage_composition"]["providers"]["dormant"] = dict(offers={"name": "future", "version": 2**32}, devices=["cpu"])
        missing = json.loads(json.dumps(target))
        del missing["stage_composition"]["stages"]["encode"]["compute"]["provider"]
        dependency = json.loads(json.dumps(target))
        dependency["stage_composition"]["providers"]["local"]["requires_slots"] = {"encode": {"optional": contract}}
        clash = json.loads(json.dumps(target))
        clash["stage_composition"]["providers"]["local"]["warmup"] = {"offset": 1}
        clash["plugin_warmups"] = {"local": {"offset": True}}
        text_devices = json.loads(json.dumps(target))
        text_devices["stage_composition"]["providers"]["local"]["devices"] = "cuda:a"
        text_optional = json.loads(json.dumps(target))
        text_optional["stage_composition"]["stages"]["encode"]["optional"]["optional"] = "false"
        future_slot = json.loads(json.dumps(target))
        future_slot["stage_composition"]["stages"]["encode"]["compute"]["requires_device"] = "npu"
        empty_name = json.loads(json.dumps(target))
        empty_name["stage_composition"]["stages"]["encode"]["optional"]["requires"]["name"] = ""
        wrong_pool = json.loads(json.dumps(target))
        wrong_pool["stage_composition"]["providers"]["local"]["memory_backings"] = ["cuda-async-pool"]
        provider["memory_backings"] = ["worker-fixed"]
        composition["providers"]["unused"] = dict(provider, memory_backings=["unmanaged"])
        manifest["targets"]["dual-queue"] = [
            dict(future_slot, profile="unknown-slot-field"),
            dict(empty_name, profile="empty-contract"),
            dict(text_devices, profile="text-devices"),
            dict(text_optional, profile="text-optional"),
            dict(wrong_pool, profile="wrong-pool"),
            dict(clash, profile="conflicting-probe"),
            dict(dependency, profile="unbound-dependency"),
            dict(wrong, profile="wrong-version"),
            dict(boolean, profile="boolean-version"),
            dict(malformed, profile="invalid-attributes"),
            dict(dormant, profile="invalid-dormant"),
            dict(missing, profile="missing-provider"),
            dict(target, profile="healthy"),
        ]
        spec.write_text(json.dumps(manifest))
        catalog = json.loads(subprocess.check_output(cmd))
        assert [p["profile"] for p in catalog["plans"]] == ["healthy"], catalog["plans"]
        for profile in ("unknown-slot-field", "empty-contract", "text-devices", "text-optional", "wrong-pool", "wrong-version", "boolean-version", "invalid-attributes", "invalid-dormant",
                        "missing-provider", "unbound-dependency", "conflicting-probe"):
            deployment.write_text(json.dumps(dict(models=[dict(path=".", device="cuda:a", profile=profile)])))
            fail = subprocess.run(cmd, text=True, capture_output=True)
            location = {"empty-contract": "encode.optional", "text-devices": "provider local", "text-optional": "encode.optional",
                        "boolean-version": "provider local", "invalid-attributes": "provider local",
                        "invalid-dormant": "provider dormant"}.get(profile, "encode.compute")
            assert fail.returncode and location in fail.stderr, fail.stderr

        # A legacy catalog can mix an unmanaged candidate and an explicitly fixed one.
        elastic = json.loads(json.dumps(target))
        elastic["stage_composition"]["providers"]["local"]["memory_backings"] = ["unmanaged"]
        manifest["targets"]["dual-queue"] = [
            dict(target, profile="requires-default-grant"),
            dict(target, profile="explicit-grant", outside_pool_mib=0, max_sessions=1),
            dict(elastic, profile="unmanaged"),
        ]
        spec.write_text(json.dumps(manifest))
        legacy = json.loads(subprocess.check_output([
            sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", root, "--device-plugin", device,
            "--device", "cuda:a", "--legacy-elastic",
        ]))
        fixed = {p["profile"]: p.get("fixed_memory") for p in legacy["plans"]}
        assert fixed == {"explicit-grant": {"outside_pool_mib": 0}, "unmanaged": None}, fixed

        # Both packages support both queues. A fixed placement should invoke just its binder.
        device.write_text(DEVICE + """
from pathlib import Path

def bind_package(queue, target, release):
    name = queue["id"]
    with Path(__file__).with_name("calls").open("a") as calls:
        print(target["provider_options"]["name"], name, file=calls)
    return name, {"program": "/bin/true"}, {}
""")
        models = []
        for name, queue in (("first", "cuda:b"), ("second", "cuda:a")):
            package = root / name
            package.mkdir()
            (package / "model.py").write_text("")
            package_target = dict(target, provider_options={"name": name})
            (package / "muxrt_model.json").write_text(json.dumps(dict(
                manifest, model=name, targets={"dual-queue": package_target})))
            models.append(dict(path=name, device=queue))
        deployment.write_text(json.dumps(dict(models=models)))
        catalog = json.loads(subprocess.check_output(cmd))
        assert (root / "calls").read_text().splitlines() == ["first cuda:b", "second cuda:a"]
        assert set(catalog["plugins"]) == {plan["plugin"] for plan in catalog["plans"]}


def check_binder_ownership():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        entry = root / "model.py"
        entry.write_text("raise AssertionError('imported at discovery')\n")
        digest = hashlib.sha256(entry.read_bytes()).hexdigest()
        target = dict(provider_options={"axes": ["time"]}, resident_mib={"cpu:0": 1},
                      work_mib={}, session_mib={})
        (root / "muxrt_model.json").write_text(json.dumps(dict(
            abi=1, tasks=["score"], files=["model.py"], entrypoint="model:load",
            targets={"dual-queue": target})))
        device = root / "device.py"
        device.write_text(DEVICE + """
def bind_package(queue, target, release):
    axis = target["provider_options"]["axes"].pop()
    domain = queue["memory_domains"].pop()
    digest = release["model.py"].pop("sha256")
    return queue["id"], {"program": "/bin/true"}, {"axis": axis, "domain": domain, "digest": digest}
""")
        catalog = json.loads(subprocess.check_output([
            sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", root, "--device-plugin", device,
            "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu",
            "--device", "cuda:a", "--device", "cuda:b",
        ]))
        assert {p["compute"][0] for p in catalog["plans"]} == {"cuda:a", "cuda:b"}
        for plan in catalog["plans"]:
            options = plan["options"]
            assert (options["axis"], options["domain"], options["digest"]) == ("time", "cpu:0", digest)
            assert plan["release"]["model.py"]["sha256"] == digest
            assert plan["resident_mib"] == {"cpu:0": 1}


def check_fallback_binds_only_eligible_providers():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model.py").write_text("def load(context): return lambda task, value: value")
        common = dict(resident_mib={"cpu:0": 1}, session_mib={}, work_mib={})
        targets = {"opaque": common, "broken": dict(common, provider_options={}),
                   "unused": dict(common, requires=["absent"], provider_options={})}
        (root / "muxrt_model.json").write_text(json.dumps(dict(
            abi=1, model="fixture", tasks=["score"], files=["model.py"],
            entrypoint="model:load", targets=targets)))
        overrides = {}
        for name in targets:
            path = root / f"{name}.py"
            path.write_text(f"from pathlib import Path\nPath({str(root / (name + '.loaded'))!r}).touch()\n"
                            "raise RuntimeError('provider unavailable')\n")
            overrides[name] = str(path)
        queues = {("cpu:0" if name == "opaque" else name):
                  dict(provider=name, ready=True, features=[], memory_domains=["cpu:0"])
                  for name in targets}
        request = dict(fallback=str(root), queues=queues, extension=dict(provider_overrides=overrides))
        result = json.loads(subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/bind_target.py"], input=json.dumps(request), text=True))
        assert [plan["compute"] for plan in result["plans"]] == [["cpu:0"]], result
        assert len(result["rejected"]) == 1 and "provider unavailable" in result["rejected"][0], result
        assert [path.stem for path in root.glob("*.loaded")] == ["broken"]

        catalog = root / "catalog.json"
        host_mib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1 << 20)
        catalog.write_text(json.dumps(dict(version=1, devices={"cpu:0": host_mib},
                                           compute_devices=queues, features={name: [] for name in queues},
                                           plans=result["plans"],
                                           plugins=result["workers"])))
        plan = result["plans"][0]["id"]
        data = {"features": [3, 1, 4]}
        job = json.dumps(dict(id="opaque-call", task="score", plan=plan, input=data)) + "\n"
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        for command in ([binaries.muxrt(), "run", catalog],
                        [binaries.example("stream_input"), catalog, plan]):
            answer = json.loads(subprocess.check_output(command, input=job, env=env, text=True))
            assert answer.get("ok") == data, answer


if __name__ == "__main__":
    trial()
    check_binder_ownership()
    check_fallback_binds_only_eligible_providers()
