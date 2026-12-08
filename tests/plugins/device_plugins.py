"""Exercise a trusted out-of-tree device provider, with real hardware inventory reported separately."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness.service import ROOT


def check_registration_update(root):
    sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
    from runtime.device_plugins import registered

    entry = root / "registration.py"
    def revision(value):
        entry.write_text(f"PLUGIN_ID='edge'\nDEVICE_ABI=1\nVALUE={value}\n")
        os.utime(entry, (1000, 1000))
        providers, errors = registered((), [entry])
        assert not errors
        return providers["edge"][0]

    before = revision(1)
    after = revision(2)
    assert before.VALUE == 1 and after.VALUE == 2 and before is not after
    assert revision(2) is after


def check_selected_binding(root):
    from runtime.device_plugins import package_binders

    marker = root / "unexpected-import"
    builtin = root / "src/plugins/devices/unrelated/device_plugin.py"
    builtin.parent.mkdir(parents=True)
    builtin.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\nPLUGIN_ID='other'\nDEVICE_ABI=1\n")
    site = root / "site.py"
    site.write_text("PLUGIN_ID='site'\nDEVICE_ABI=1\ndef bind_package(): return 7\n")
    overrides = {"provider_overrides": {"site": str(site), "other": str(builtin)}}
    assert package_binders([builtin], overrides, {"site"})["site"]() == 7
    assert not marker.exists()
    site.write_text("PLUGIN_ID='wrong'\nDEVICE_ABI=1\n")
    try:
        package_binders([builtin], overrides, {"site"})
    except ValueError as error:
        assert "selected device provider site" in str(error) and "wrong" in str(error)
    else:
        raise AssertionError("changed provider identity was accepted")
    assert not marker.exists()


def check_gpu_placement(root):
    registration = root / "gpu_plugin.py"
    bound = root / "bound-queues"
    registration.write_text(f"from pathlib import Path\nBOUND = Path({str(bound)!r})\n" + """PLUGIN_ID = "site-accelerators"
DEVICE_ABI = 1
def probe():
    return {"domains": {}, "compute": {
        name: dict(device_class=kind, ready=ready, memory_domains=["cpu:0"])
        for name, kind, ready in (("tile:0", "gpu", True), ("tile:1", "npu", True),
                                  ("tile:2", "gpu", False))
    }}
def bind_package(queue, target, release):
    with BOUND.open("a") as log:
        print(queue["id"], file=log)
    assert queue["id"] == "tile:0", "non-GPU or offline queue bound"
    return None, None, {}
""")
    package = root / "counter"
    package.mkdir()
    (package / "model.py").write_text("""def load(context):
    backing = bytearray(8 << 20)
    def predict(task, x):
        return {"value": x + 1, "queue": context["device"]}
    predict.fixed_memory_receipt = lambda: {"backed_bytes": len(backing)}
    return predict
""")
    spec = dict(abi=1, model="counter", tasks=["count"], files=["model.py"], entrypoint="model:load",
                targets={"site-accelerators": dict(provider_options={}, resident_mib={"cpu:0": 8},
                                                    session_mib={}, work_mib={})})
    (package / "muxrt_model.json").write_text(json.dumps(spec))
    command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--gpu-only", "--device-plugin",
               registration, "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu"]
    catalog = json.loads(subprocess.check_output(command))
    assert bound.read_text().splitlines() == ["tile:0"]
    bound.unlink()
    explicit = [item for item in command if item != "--gpu-only"] + ["--device", "tile:0"]
    selected = json.loads(subprocess.check_output(explicit))
    assert bound.read_text().splitlines() == ["tile:0"], "an excluded queue ran its package hook"
    assert set(selected["compute_devices"]) == set(catalog["compute_devices"])
    assert selected["plans"] == catalog["plans"]
    plan, = catalog["plans"]
    assert plan["compute"] == ["tile:0"] and plan["resident_mib"] == {"cpu:0": 8}
    assert plan["fixed_memory"] and catalog["devices"].keys() == {"cpu:0"}
    catalog_file = root / "gpu-catalog.json"
    catalog_file.write_text(json.dumps(catalog))
    env = dict(os.environ, MUXRT_CACHE=str(root / "gpu-cache"))
    job = json.dumps(dict(id="one", task="count", plan=plan["id"], input=2)) + "\n"
    for entry in ([ROOT / "target/release/muxrt", "run", catalog_file],
                  [ROOT / "target/release/examples/stream_input", catalog_file, plan["id"]]):
        result = json.loads(subprocess.check_output(entry, input=job, text=True, env=env))
        assert result.get("ok") == {"value": 3, "queue": "tile:0"}, result
    failed = subprocess.run(command + ["--disable-device-plugin", "site-accelerators"],
                            capture_output=True, text=True)
    assert failed.returncode and "requires a ready GPU compute queue" in failed.stderr


def check_profile_placement(root):
    package = root / "projector"
    package.mkdir()
    (package / "model.py").write_text("raise AssertionError('model loaded during placement')\n")
    target = dict(resident_mib={}, session_mib={}, work_mib={})
    manifest = dict(abi=1, model="projector", tasks=["project"], files=["model.py"],
                    entrypoint="model:load", targets={"cuda": target, "site": target})
    (package / "muxrt_model.json").write_text(json.dumps(manifest))
    # The queues share host memory. Only the first one also owns a CUDA pool.
    registrations = []
    for provider, name, domains in [("cuda", "graphics-slot", {"cuda:physical": 512}),
                                    ("site", "cuda:host-backed", {})]:
        path = root / (provider + "-placement.py")
        queue = dict(ready=True, device_class="gpu", memory_domains=[*domains, "cpu:0"])
        report = dict(domains=domains, compute={name: queue})
        path.write_text(f"PLUGIN_ID={provider!r}\nDEVICE_ABI=1\ndef probe(): return {report!r}\n")
        registrations.extend(["--device-plugin", path])
    profile = dict(cases=[dict(task="project", inputs=[1])])
    tiers = [dict(id="one", task="project", width=1, lengths={"/features": 1}, floor_mib=8)]
    overrides = []
    for flag, value in [("--memory-profiles", profile), ("--execution-tiers", tiers)]:
        path = root / (flag + ".json")
        path.write_text(json.dumps({"projector": value}))
        overrides.extend([flag, path])
    command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "graphics-slot",
               "--device", "cuda:host-backed", *registrations, *overrides]
    plans = {p["compute"][0]: p for p in json.loads(subprocess.check_output(command))["plans"]}
    assert plans["graphics-slot"]["memory_profile"] == profile
    assert plans["graphics-slot"]["execution_tiers"] == tiers
    assert "memory_profile" not in plans["cuda:host-backed"]
    assert "execution_tiers" not in plans["cuda:host-backed"]


def trial():
    model=ROOT / "src/products/muxrt/examples/recurrent_sensor"
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        check_registration_update(folder)
        check_selected_binding(folder)
        check_gpu_placement(folder)
        check_profile_placement(folder)
        plugin=folder/"device_plugin.py"
        (folder/"caps.py").write_text('QUEUE = "protocol-test:0"\n')
        plugin.write_text('''from .caps import QUEUE
from runtime.extension import load_module
PLUGIN_ID="test-device"
DEVICE_ABI=1
def probe():
    return dict(domains={},compute={QUEUE:dict(ready=True,memory_domains=["cpu:0"],features=["test"])})
def plans(folder,options,queues,root):
    models=load_module(folder/"adapter.py")
    workers, plans=models.describe(folder, options, {}, {}, root)
    p=plans[0]
    p.update(id="sensor@test-device",compute=[QUEUE],requires={QUEUE:["test"]})
    return workers,plans
''')
        broken=folder/"broken.py"
        broken.write_text('PLUGIN_ID="broken"\nDEVICE_ABI=1\ndef probe(): raise OSError("test probe unavailable")\n')
        args=[sys.executable,ROOT / "src/products/muxrt/tools/catalog.py",model,"--legacy-elastic","--catalog-adapter",model/"adapter.py",
              "--device-plugin",plugin,"--device-plugin",broken]
        manifest=folder/"catalog.json"
        manifest.write_bytes(subprocess.check_output(args))
        cat=json.loads(manifest.read_text())
        assert {p["id"] for p in cat["plans"]}=={"recurrent_sensor@cpu","sensor@test-device"}
        assert cat["device_probe_errors"]["broken"]=="test probe unavailable"
        assert "protocol-test:0" not in cat["devices"]
        assert cat["compute_devices"]["protocol-test:0"]["memory_domains"]==["cpu:0"]
        job=dict(id="external-device",task="filter-series",plan="sensor@test-device",
                 devices=["protocol-test:0"],input={"observations":[.2,.5,-.1]})
        line=json.dumps(job)+"\n"
        def execute(cmd):
            return json.loads(subprocess.check_output(cmd,input=line,text=True))["ok"]
        service=execute([ROOT/"target/release/muxrt","run",manifest])
        sdk=execute([ROOT/"target/release/examples/stream_input",manifest,job["plan"]])
        weights=json.loads((model/"weights.json").read_text())
        value=0
        for x in job["input"]["observations"]:
            value=math.tanh(weights["input_weight"]*x+weights["state_weight"]*value+weights["bias"])
        assert sdk == service and sdk["observations"] == 3
        assert math.isclose(value,sdk["estimate"],rel_tol=1e-14)
        filtered=json.loads(subprocess.check_output(args+["--device","protocol-test:0"]))
        assert [p["id"] for p in filtered["plans"]]==[job["plan"]]
        disabled=json.loads(subprocess.check_output(args+["--disable-device-plugin","test-device"]))
        assert [p["id"] for p in disabled["plans"]]==["recurrent_sensor@cpu"]
        replace=folder/"replacement.py"
        replace.write_text('PLUGIN_ID="intel-npu"\nDEVICE_ABI=1\ndef probe():return dict(domains={},compute={})\n')
        replaced=json.loads(subprocess.check_output(args+["--device-plugin",replace]))
        assert not any(q["provider"]=="intel-npu" for q in replaced["compute_devices"].values())
        assert {p["id"] for p in replaced["plans"]}=={p["id"] for p in cat["plans"]}
        return dict(protocol_fixture=dict(queue="protocol-test:0",simulated=True,shared_domain="cpu:0",sdk=sdk,service=service,
                                          probe_failure_isolated=True,disabled_plugin_removed=True,replaced_builtin_by_id=True),
                    hardware_inventory={k:v for k,v in cat["compute_devices"].items() if k!="protocol-test:0"})


if __name__=="__main__":
    print(json.dumps(trial(),ensure_ascii=False,indent=2))
