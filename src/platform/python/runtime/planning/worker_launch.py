"""Resolve a target's worker process and release inputs during catalog construction."""

from urllib.parse import quote

from runtime.plugin_contract import RUNNER_ADAPTER_ROLES, parse_entrypoint

from .plugins import release_entrypoint


def resolve_worker(target, binding, *, args, root, default_entrypoint, release,
                   declaration, revision, device, candidate, environment):
    worker, command, options = binding.worker, binding.command, binding.options
    if "result_encoder" in target:
        if "native_worker" in target or (worker is not None and "python_worker" not in target):
            raise ValueError("result_encoder requires a Python worker")
        parse_entrypoint(target["result_encoder"])
    if "python_worker" in target and (
        "entrypoint" in target or "native_worker" in target or "provider_options" in target
    ):
        raise ValueError("python_worker requires its own process entrypoint")
    if "entrypoint" in target and (worker is not None or "native_worker" in target):
        raise ValueError("a Python entrypoint requires the Python package worker")
    if any(role in target for role in RUNNER_ADAPTER_ROLES) and (
        worker is not None or "native_worker" in target or "python_worker" in target
    ):
        raise ValueError("Python adapter entrypoints require the Python model package worker")
    if "stage_entrypoints" in target and (worker is not None or "native_worker" in target):
        raise ValueError("Python stage entrypoints require a Python worker")
    if "native_worker" in target:
        program = target["native_worker"]
        if not isinstance(program, str) or program == declaration or program not in release:
            raise ValueError("native_worker must name an executable in the target files")
        release = dict(release)
        release[program] = dict(release[program], executable=True)
        # Device-specific bindings may also supply graph ports, loader arguments and libraries.
        launch = command if worker is not None else {}
        env = {**environment, **launch.get("env", {})}
        command = dict(launch, program=f"@release/{program}", env=env)
        worker = (f"muxrt-native-v1@{revision}@{candidate}" if "provider_options" in target
                  else f"muxrt-native-v1@{device}@{quote(program, safe='')}")
        extra = target.get("worker_options", {})
        if not isinstance(extra, dict):
            raise ValueError("worker_options must be a JSON object")
        # Platform-owned keys (entry, revision, codec, timeout) win over package options.
        options = dict(extra, **options, entry=f"@release/{declaration}")
    elif "python_worker" in target:
        entry = target["python_worker"]
        if not isinstance(entry, str) or entry == declaration or entry not in release:
            raise ValueError("python_worker must name a script in the target release")
        worker = f"muxrt-python-abi-v1@{revision}@{candidate}"
        command = {
            "program": args.python,
            "args": [str(root / "src/platform/python/runtime/abi_worker.py"), f"@release/{entry}"],
            "profile_identity_args": [str(root / "src/platform/python/runtime/python_identity.py"), "--abi-worker"],
            "env": environment,
        }
        if "stage_entrypoints" in target or "result_encoder" in target:
            command["env"] = dict(command["env"], MUXRT_RELEASE_ROOT="@release/")
        options = target.get("worker_options", {})
        if not isinstance(options, dict):
            raise ValueError("worker_options must be a JSON object")
    elif worker is None:
        worker = f"muxrt-model-v1@{device}"
        command = {
            "program": args.python,
            "args": [str(root / "src/platform/python/runtime/package_worker.py")],
            "profile_identity_args": [str(root / "src/platform/python/runtime/python_identity.py")],
            "env": environment,
        }
        options = dict(options, entry=f"@release/{declaration}")
        if "entrypoint" in target or declaration.endswith(".json"):
            module, factory = release_entrypoint(
                target.get("entrypoint", default_entrypoint), release, "entrypoint"
            )
            options.update(package_module=module, package_factory=factory)
    if "worker_options" in target and "python_worker" not in target and "native_worker" not in target:
        raise ValueError("worker_options requires python_worker or native_worker")
    return worker, command, options, release
