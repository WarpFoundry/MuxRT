"""Recalibrate an unchanged model release when its installed runner changes."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def cached_helper(path, iteration, python):
    """Keep source bytes and timestamps fixed while changing what the interpreter loads."""
    if iteration == 0:
        stamp = (1_000_000_000, 1_000_000_000)
        path.write_text('SIZE = int("00000001")\n')
        os.utime(path, ns=stamp)
        subprocess.run([python, "-c", "import py_compile,sys; py_compile.compile(sys.argv[1], doraise=True, "
                        "invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)", path], check=True)
        path.write_text('SIZE = int("67108864")\n')
        os.utime(path, ns=stamp)
    elif iteration == 2:
        cached, = (path.parent / "__pycache__").glob("storage.*.pyc")
        cached.unlink()


def trial(root, python, binary, *, helper=False, provider_helper=False, cached_bytecode=False, opaque_probe=False,
          change_launcher=False, change_script=False, change_context=False, change_loader=False, change_verifier=False, builtin_stage=False, change_sampler=False, site_memory=False, stage_export=False, prime_with=None):
    package = root / "package"
    package.mkdir()
    (package / "model.py").write_text("def load(context): return 2\n")
    installed = root / "extensions"
    module = installed / "installed_projection"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("")
    contract = dict(name="projection", version=1)
    target = dict(resident_mib={"$device": 512}, work_mib={"$device": 128}, session_mib={},
                  task_runner=dict(source="installed", entrypoint="installed_projection.runner:attach"),
                  memory_profile=dict(cases=[dict(task="project", inputs=[[3]])]),
                  stage_composition=dict(stages={"project": {"forward": dict(requires=contract, provider="gpu")}},
                                         providers={"gpu": dict(offers=contract, devices=["cuda"])}))
    if stage_export:
        del target["task_runner"]
        target["stage_entrypoints"] = {
            "gpu": dict(source="installed", entrypoint="installed_projection.runner:allocate"),
            "unused": dict(source="installed", entrypoint="absent_provider:allocate"),
        }
        target["stage_composition"]["providers"]["unused"] = dict(offers=contract, devices=["cuda"])
        (package / "model.py").write_text(
            "def load(context):\n"
            "    def bind(selected):\n"
            "        predict.table = context['stage_providers']['project']['forward'](2)\n"
            "        return selected\n"
            "    def predict(task, values):\n"
            "        return [int(predict.table[0].item()) * x for x in values]\n"
            "    predict.bind_stages = bind\n"
            "    return predict\n"
        )
    if provider_helper:
        (module / "muxrt-profile.json").write_text(json.dumps({"runner": ["installed_projection.storage"]}))
        helper = True
    elif helper:
        target["memory_profile"]["python_modules"] = ["installed_projection.storage"]
    if change_verifier:
        target["memory_profile"]["python_modules"] = ["runtime.speculation"]
    if builtin_stage:
        del target["task_runner"]
        (package / "model.py").write_text(
            "import torch\n"
            "from runtime.release_modules import SIZE\n"
            "def load(context):\n"
            "    def bind(selected):\n"
            "        predict.table = torch.full((SIZE,), 2, device='cuda', dtype=torch.int8)\n"
            "        return selected\n"
            "    def predict(task, values):\n"
            "        return [int(predict.table[0].item()) * x for x in values]\n"
            "    predict.bind_stages = bind\n"
            "    return predict\n"
        )
    spec = dict(abi=1, model="projection", entrypoint="model:load", tasks=["project"],
                files=["model.py"], targets={"cuda": target})
    (package / "muxrt_model.json").write_text(json.dumps(spec))
    deployment = {"models": [dict(path=str(package), outside_pool_mib=192, prewarm=False)]}
    env = dict(os.environ, MUXRT_MODEL_PYTHON=str(python), MUXRT_CATALOG_TOOL=str(ROOT / "tools/catalog.py"),
               MUXRT_CACHE=str(root / "cache"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(installed), os.environ.get("PYTHONPATH", "")]))
    if stage_export == "archive":
        archive = root / "projection.zip"
        env["PYTHONPATH"] = os.pathsep.join([str(archive), os.environ.get("PYTHONPATH", "")])
    if opaque_probe:
        launcher = root / "worker"
        launcher.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in */python_identity.py) echo '{\"runtime\":\"static\"}'; exit 0;; esac\n"
            f"exec {shlex.quote(str(python))} \"$@\"\n"
        )
        launcher.chmod(0o755)
        env["MUXRT_MODEL_PYTHON"] = str(launcher)
    if change_launcher:
        program = root / "bin" / "projection-worker"
        program.parent.mkdir()
        probes = root / "profile-probes"
        env.update(MUXRT_MODEL_PYTHON=program.name, PYTORCH_ALLOC_CONF="backend:native",
                   PYTORCH_CUDA_ALLOC_CONF="backend:native",
                   PATH=os.pathsep.join([str(program.parent), env["PATH"]]))
    if change_script or change_context or change_loader or change_verifier or change_sampler or site_memory:
        deployment_file = root / "deployment.json"
        deployment_file.write_text(json.dumps(deployment))
        deployment = json.loads(subprocess.check_output(
            [sys.executable, ROOT / "tools/catalog.py", "--deployment", deployment_file], env=env
        ))
        plan, = deployment["plans"]
    if change_loader or change_verifier or change_sampler:
        runtime = root / "src/runtime"
        shutil.copytree(ROOT / "src/runtime", runtime, ignore=shutil.ignore_patterns("__pycache__"))
        for directory in ("plugins", "compat"):
            if directory == "plugins" and (change_sampler or change_verifier):
                shutil.copytree(ROOT / "src/plugins", runtime.parent / directory, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                (runtime.parent / directory).symlink_to(ROOT / "src" / directory, target_is_directory=True)
        worker = deployment["plugins"][plan["plugin"]]
        worker["args"][0] = str(runtime / "package_worker.py")
        worker["profile_identity_args"] = [str(runtime / "python_identity.py")]
        loader = runtime / "release_modules.py"
        if change_verifier:
            loader = runtime.parent / "plugins/decoding/verification.py"
        original = loader.read_text()
        if change_sampler:
            sampler = runtime.parent / "plugins/devices/cuda/profile_memory.py"
            sample_source = sampler.read_text()
    if site_memory:
        worker = deployment["plugins"][plan["plugin"]]
        worker.setdefault("env", {})["MUXRT_WORKER_MEMORY_PROVIDER"] = "site_memory"
        sampler = installed / "site_memory.py"
        sample_source = ("from plugins.devices.cuda.device_plugin import prepare_fixed_pool\n"
                         "from plugins.devices.cuda.profile_memory import snapshot\n")
    if change_context:
        context_file = root / "allocation_context.py"
        plan["options"]["package_context"] = str(context_file)
    if change_script:
        script = root / "worker-entry.py"
        deployment["plugins"][plan["plugin"]]["args"].insert(0, script.name)
    rows = []
    sizes = [1, 1, 64 << 20, 64 << 20]
    if prime_with:
        sizes.insert(0, 1)
    for i, size in enumerate(sizes):
        if cached_bytecode:
            cached_helper(module / "storage.py", i, python)
        elif helper:
            (module / "storage.py").write_text(f"SIZE = {size}\n")
        allocation = "from .storage import SIZE" if helper else f"SIZE = {size}"
        if change_launcher:
            allocation = 'import os\nSIZE = int(os.environ["PROJECTION_STORAGE"])'
            program.write_text(
                "#!/bin/sh\n"
                'case "$1" in */python_identity.py) role=probe;; *) role=worker;; esac\n'
                f'echo "$role|$CUDA_VISIBLE_DEVICES|$PYTORCH_ALLOC_CONF|$PYTORCH_CUDA_ALLOC_CONF" >> {shlex.quote(str(probes))}\n'
                f'export PROJECTION_STORAGE={size:08d}\nexec {shlex.quote(str(python))} "$@"\n'
            )
            probes.write_text("")
            program.chmod(0o755)
            os.utime(program, ns=(1_000_000_000, 1_000_000_000))
        if change_script:
            allocation = 'import os\nSIZE = int(os.environ["PROJECTION_STORAGE"])'
            script.write_text(
                f'import os, sys\nos.environ["PROJECTION_STORAGE"] = "{size:08d}"\n'
                'os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n'
            )
            os.utime(script, ns=(1_000_000_000, 1_000_000_000))
        if change_loader:
            allocation = "from runtime.release_modules import SIZE"
            loader.write_text(original + f'\nSIZE = int("{size:08d}")\n')
            os.utime(loader, ns=(1_000_000_000, 1_000_000_000))
        if change_verifier:
            allocation = "from runtime.speculation import greedy_commit\nSIZE = greedy_commit.workspace_bytes"
            loader.write_text(original + f'\ngreedy_commit.workspace_bytes = int("{size:08d}")\n')
        if change_sampler or site_memory:
            allocation = "SIZE = 1"
            sampler.write_text(sample_source + f'''
_original = snapshot
_scratch = None

def snapshot(domain, reset):
    global _scratch
    sample = _original(domain, reset)
    if _scratch is None:
        import torch
        _scratch = torch.zeros(int("{size:08d}"), device="cuda", dtype=torch.uint8)
    return sample
''' + ('\nprofile_memory = snapshot\n' if site_memory else ''))
            os.utime(sampler, ns=(1_000_000_000, 1_000_000_000))
        extent = "SIZE"
        if change_context:
            allocation = ""
            extent = 'context["provider"]["extent"]'
            context_file.write_text(f'def load_context(plan): return {{"extent": int("{size:08d}")}}\n')
            os.utime(context_file, ns=(1_000_000_000, 1_000_000_000))
            if i == 0:
                # A timestamp-valid cache for the old, same-size file survives replacement.
                import py_compile
                py_compile.compile(str(context_file), doraise=True,
                                   invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        (module / "runner.py").write_text(f"""import torch
{allocation}

def attach(weight, context, options):
    table = None
    def bind(selected):
        nonlocal table
        table = torch.full(({extent},), weight, device="cuda", dtype=torch.int8)
        return selected
    def predict(task, values):
        return [int(table[0].item()) * x for x in values]
    predict.bind_stages = bind
    return predict
""")
        if stage_export:
            (module / "runner.py").write_text(
                f"import torch\ndef allocate(weight):\n"
                f"    return torch.full(({size},), weight, device='cuda', dtype=torch.int8)\n"
            )
        if stage_export == "archive" and i in (0, 2):
            with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
                for path in sorted(module.glob("*.py")):
                    bundle.write(path, path.relative_to(installed))
        start = perf_counter()
        with serve(root, deployment, env, binary=prime_with if prime_with and i == 0 else binary) as sock:
            (plan,) = call(sock, {"models": True})["plans"]
            reply = call(sock, dict(id="one", plan=plan, task="project", input=[3]))
            first_reply_ms = 1000 * (perf_counter() - start)
            assert reply.get("ok") == [6], (reply, call(sock, {"instances": True})["instances"][plan]["lifecycle"])
            state = call(sock, {"instances": True})["instances"][plan]
            record = state["lifecycle"]["memory_profile"]
            rows.append(dict(plan=plan, bytes=size, source=record["source"], key=record["key"],
                             tensor_bytes=record["load"]["tensor_bytes"], output=reply["ok"]))
        if stage_export == "archive":
            rows[-1]["service_start_to_first_reply_ms"] = first_reply_ms
        if change_launcher:
            launches = [row.split("|") for row in probes.read_text().splitlines()]
            rows[-1]["identity_probes"] = sum(role == "probe" for role, *_ in launches)
            rows[-1]["launch_environments"] = launches
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("python", "binary", "output"):
        cli.add_argument(arg, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--stage-export", action="store_true", help="change a selected installed stage while an unselected export is absent")
    mode.add_argument("--archived-stage", dest="stage_export", action="store_const", const="archive",
                      help="load the selected stage from an independently installed zip archive")
    mode.add_argument("--provider-helper", action="store_true", help="discover the helper through the installed plugin declaration")
    mode.add_argument("--helper", action="store_true", help="change only an installed dependency of the entry module")
    mode.add_argument("--cached-bytecode", action="store_true", help="remove timestamp-valid old helper bytecode with the source unchanged")
    mode.add_argument("--opaque-probe", action="store_true", help="report runtime version without adapter fingerprints")
    mode.add_argument("--change-launcher", action="store_true", help="replace a PATH launcher at the same size and mtime")
    mode.add_argument("--change-script", action="store_true", help="replace a relative worker script at the same size and mtime")
    mode.add_argument("--change-loader", action="store_true", help="replace only the engine plugin loader")
    mode.add_argument("--change-verifier", action="store_true", help="change the implementation behind an ABI 1 verifier import")
    mode.add_argument("--change-sampler", action="store_true", help="change only the installed CUDA memory sampler")
    mode.add_argument("--site-memory", action="store_true", help="change an independently installed worker memory provider")
    mode.add_argument("--builtin-stage", action="store_true", help="change only the engine loader for a release with an internal stage")
    mode.add_argument("--change-context", action="store_true", help="replace a device context at the same size and mtime")
    mode.add_argument("--prime-cache-with", type=Path, help="prime the fixed CUDA cache with a pre-environment-key binary")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        rows = trial(Path(tmp), args.python.absolute(), args.binary.resolve(),
                     helper=args.helper or args.cached_bytecode, provider_helper=args.provider_helper, cached_bytecode=args.cached_bytecode,
                     opaque_probe=args.opaque_probe, change_launcher=bool(args.change_launcher or args.prime_cache_with),
                     change_script=args.change_script, change_context=args.change_context, change_loader=args.change_loader or args.builtin_stage,
                     change_verifier=args.change_verifier, builtin_stage=args.builtin_stage, change_sampler=args.change_sampler, site_memory=args.site_memory,
                     stage_export=args.stage_export, prime_with=args.prime_cache_with)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["plan"] for r in rows}) == 1
    if args.prime_cache_with:
        assert rows[0]["source"] == "measured" and rows[0]["key"] != rows[1]["key"]
        rows = rows[1:]
    if args.opaque_probe:
        assert all(r["source"] == "measured" for r in rows), rows
    else:
        assert [r["source"] for r in rows] == ["measured", "cache", "measured", "cache"], rows
        assert rows[0]["key"] == rows[1]["key"] != rows[2]["key"] == rows[3]["key"]
    assert rows[2]["tensor_bytes"] - rows[0]["tensor_bytes"] >= (63 << 20)

    if args.change_launcher or args.prime_cache_with:
        for row in rows:
            environments = row["launch_environments"]
            assert {role for role, *_ in environments} == {"probe", "worker"}
            expected = [row["plan"].rsplit("@cuda:", 1)[1], "backend:cudaMallocAsync", "backend:cudaMallocAsync"]
            assert all(values == expected for _, *values in environments), row
