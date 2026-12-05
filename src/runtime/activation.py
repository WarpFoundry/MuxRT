"""Activate a resolved plan in the Python worker before it serves a session."""

from copy import deepcopy


class LoadedPackage:
    def __init__(self, model, receipt, warmups=None):
        self.model = model
        self.receipt = receipt
        self.warmups = warmups


# ABI 1 loaders may wrap their model and physical backing receipt directly.
DeviceBackedModel = LoadedPackage


class PackageWarmups:
    """Startup callbacks owned by one activation, independent of runner adapters."""

    def __init__(self):
        self.probes = {}

    def register_warmup(self, name, probe):
        if self.probes is None:
            raise ValueError("plugin warmups can only be registered during activation")
        if name in self.probes:
            raise ValueError(f"plugin warmup already registered: {name}")
        self.probes[name] = probe

    def resolve_warmups(self, plan, runner):
        legacy = getattr(runner, "plugin_warmups", {})
        if not isinstance(legacy, dict):
            raise ValueError("runner plugin_warmups must be a mapping")
        for name, probe in legacy.items():
            self.register_warmup(name, probe)
        declared = plan.get("plugin_warmups", {})
        if self.probes.keys() != declared.keys() or not all(map(callable, self.probes.values())):
            raise ValueError(f"plugin warmup registrations must match the plan: declared={list(declared)}, registered={list(self.probes)}")
        probes, self.probes = self.probes, None
        return probes


class _BoundTargetAdapters:
    """Attach the remaining release adapters after their target acknowledges binding."""

    def __init__(self, target, adapters, context):
        self.target = target
        self.bind_stages = getattr(target, "bind_stages", None)
        self.adapters = adapters
        self.context = context

    def build(self):
        runner = self.target
        for attach, options in self.adapters:
            runner = attach(runner, self.context, options)
        return runner


def compose_adapters(model, adapters, context, selected):
    remaining = iter(adapters)
    for attach, options in remaining:
        if selected and getattr(attach, "requires_bound_target", False):
            return _BoundTargetAdapters(model, [(attach, options), *remaining], context)
        model = attach(model, context, options)
    return model


def activate(plan, load, prepare_runner, checkpoint_factory):
    expected = plan.get("stage_bindings")
    # Release code can consume or normalize its own configuration during LOAD.
    package_plan = deepcopy(plan)
    selected = package_plan.get("stage_bindings")
    backend = load(package_plan)
    package = backend if isinstance(backend, LoadedPackage) else None
    if package is not None:
        backend = package.model
    if expected is not None:
        bind = getattr(backend, "bind_stages", None)
        if expected and not callable(bind):
            raise ValueError("package must implement bind_stages for the selected providers")
        confirmed = bind(selected) if expected else {}
        if confirmed != expected:
            raise ValueError("worker did not bind the selected stage providers")

    if isinstance(backend, _BoundTargetAdapters):
        backend = backend.build()
    if prepare_runner is not None:
        backend = prepare_runner(plan, backend)
    report = getattr(backend, "load_report", None)
    if expected is not None:
        if report is not None and not isinstance(report, dict):
            report = {"model_report": report}
        report = dict(report or {}, stage_bindings=expected)

    checkpoint = None
    if checkpoint_factory is not None:
        checkpoint = checkpoint_factory(plan, backend)
        if isinstance(report, dict):
            report = {k: v for k, v in report.items()
                      if k not in ("snapshot_protocol", "snapshot_group", "host_checkpoint", "verified_input_snapshot")}
        if checkpoint is not None:
            report = dict(report or {}, snapshot_group=checkpoint.group,
                          snapshot_protocol=checkpoint.protocol, host_checkpoint="directory-v1")
            if getattr(checkpoint, "verified_input_snapshot", False):
                report["verified_input_snapshot"] = True

    probes = (package.warmups.resolve_warmups(plan, backend) if package is not None and package.warmups is not None
              else getattr(backend, "plugin_warmups", {}))
    receipt = package.receipt if package is not None else None
    return backend, checkpoint, report, receipt, probes
