"""Exercise a trusted out-of-tree device provider, with real hardware inventory reported separately."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.integration.service import ROOT


def check_registration_update(root):
    sys.path.insert(0, str(ROOT / "src"))
    from runtime.device_plugins import registered

    entry = root / "registration.py"
    def revision(value):
        entry.write_text(f"PLUGIN_ID='edge'\nDEVICE_ABI=1\nVALUE={value}\n")
        os.utime(entry, (1000, 1000))
        providers, errors = registered(root, [entry])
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
    assert package_binders(root, overrides, {"site"})["site"]() == 7
    assert not marker.exists()
    site.write_text("PLUGIN_ID='wrong'\nDEVICE_ABI=1\n")
    try:
        package_binders(root, overrides, {"site"})
    except ValueError as error:
        assert "selected device provider site" in str(error) and "wrong" in str(error)
    else:
        raise AssertionError("changed provider identity was accepted")
    assert not marker.exists()


def trial():
    model=ROOT/"examples/recurrent_sensor"
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        check_registration_update(folder)
        check_selected_binding(folder)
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
        args=[sys.executable,ROOT/"tools/catalog.py",model,"--legacy-elastic","--catalog-adapter",model/"adapter.py",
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
