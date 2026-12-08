"""Activate a resolved plan in the Python worker before it serves a session."""

from copy import deepcopy

from runtime.forward import SingleForward
from runtime.worker_frames import bind_frame_encoder


class LoadedPackage:
    def __init__(self, model, receipt, warmups=None, *, adapters=(), context=None):
        self.model = model
        self.receipt = receipt
        self.warmups = warmups
        self.adapters = adapters
        self.context = context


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


def bind_warmups(plan, runner, registrations):
    if registrations is not None:
        return registrations.resolve_warmups(plan, runner)
    # ABI workers may export extra callbacks for older hosts. A declared probe
    # must be callable before this runner can replace the current activation.
    probes = dict(getattr(runner, "plugin_warmups", None) or {})
    for name in plan.get("plugin_warmups", {}):
        if not callable(probes.get(name)):
            raise ValueError(f"missing callable for declared plugin warmup: {name}")
    return probes


def confirm_stages(target, expected):
    bind = getattr(target, "bind_stages", None)
    if not callable(bind):
        raise ValueError("package must implement bind_stages for the selected providers")
    if bind(deepcopy(expected)) != expected:
        raise ValueError("worker did not bind the selected stage providers")


def bind_runner(target, expected, adapters, context):
    """Bind once, before the first adapter that consumes an already-bound runner."""
    pending = bool(expected)
    for attach, options in adapters:
        if pending and getattr(attach, "requires_bound_target", False):
            confirm_stages(target, expected)
            pending = False
        target = attach(target, context, options)
    if pending:
        confirm_stages(target, expected)
    return target


class WorkerActivation:
    """Handles owned by one loaded runner. Sessions and physical grants live outside it."""

    def __init__(self, plan, runner, checkpoint, device_receipt, warmups, result_encoder):
        self.result_encoder = result_encoder
        self.plan = plan
        self.runner = runner
        self.checkpoint = checkpoint
        self.staging_bound = getattr(checkpoint, "staging_bound", None)
        self.device_receipt = device_receipt
        self.warmups = warmups
        self.next_work = getattr(runner, "next_work_mib", None)
        self.read_pools = getattr(runner, "resident_pool_bytes", None)
        self.resident_demand = getattr(runner, "resident_demand", None)

    def report_session(self, ident, session, result, *, restored=False):
        bound = self.staging_bound
        if bound is None and self.next_work is None:
            return
        updates = {}
        if bound is not None:
            try:
                size = bound(ident, session)
            except Exception:
                size = None
            if type(size) is int and 0 <= size < 1 << 64:
                updates["checkpoint_staging_bytes"] = size

        report = result if restored else result.get("telemetry")
        if report is not None and not isinstance(report, dict):
            return
        if self.next_work is not None and session.boundary is None and "next_work_mib" not in (report or {}):
            # Optional estimates must not invalidate a completed step or restore.
            try:
                work = self.next_work(session.state)
            except Exception:
                work = None
            if isinstance(work, dict) and all(
                type(k) is str and type(v) is int and 0 <= v < 1 << 64 for k, v in work.items()
            ):
                updates["next_work_mib"] = work
        if updates:
            if report is None:
                result["telemetry"] = updates
            else:
                report.update(updates)

    def fixed_ready(self, pool):
        verify = getattr(self.runner, "fixed_warmup", None)
        if pool is not None and not (verify or self.plan.get("memory_profile") or self.plan.get("warmup") is not None):
            raise ValueError("fixed pool needs boundary inputs in memory_profile, warmup, or a model fixed_warmup hook")
        boundary = verify(deepcopy(self.plan)) if verify else None
        receipt = pool.receipt() if pool is not None else self.device_receipt
        if receipt is None:
            report = getattr(self.runner, "fixed_memory_receipt", None)
            if report is None:
                raise ValueError("backend does not confirm a fixed device allocation")
            receipt = report()
        # A device can reuse its backing receipt. Boundary evidence belongs to
        # this invocation and must never be written back into the device object.
        return dict(receipt, boundary=boundary) if boundary is not None else receipt

    def load_reply(self, report):
        if self.read_pools is not None:
            report = dict(report or {}, resident_pool_bytes=self.read_pools())
        reply = {"ok": report}
        if type(self.runner) is SingleForward:
            reply["stateless_infer"] = True
        if getattr(self.runner, "input_tick", False) is True:
            reply["input_tick"] = True
        return reply


def activate(plan, load, prepare_runner, checkpoint_factory):
    encoder_name = plan.get("result_encoder")
    encoder = bind_frame_encoder(encoder_name)
    expected = plan.get("stage_bindings")
    # Release code can consume or normalize its own configuration during LOAD.
    backend = load(deepcopy(plan))
    package = backend if isinstance(backend, LoadedPackage) else None
    if package is not None:
        backend = bind_runner(package.model, expected, package.adapters, package.context)
    elif expected:
        confirm_stages(backend, expected)
    if prepare_runner is not None:
        backend = prepare_runner(deepcopy(plan), backend)
    report = getattr(backend, "load_report", None)
    if isinstance(report, dict):
        report = {k: v for k, v in report.items() if k not in ("stage_bindings", "result_encoder")}
    if expected is not None or encoder_name is not None:
        if report is not None and not isinstance(report, dict):
            report = {"model_report": report}
        if report is None:
            report = {}
        if expected is not None:
            report["stage_bindings"] = expected
        if encoder_name is not None:
            report["result_encoder"] = encoder_name

    checkpoint = None
    if checkpoint_factory is not None:
        checkpoint = checkpoint_factory(deepcopy(plan), backend)
        if isinstance(report, dict):
            report = {k: v for k, v in report.items()
                      if k not in ("snapshot_protocol", "snapshot_group", "host_checkpoint", "verified_input_snapshot")}
        if checkpoint is not None:
            report = dict(report or {}, snapshot_group=checkpoint.group,
                          snapshot_protocol=checkpoint.protocol, host_checkpoint="directory-v1")
            if getattr(checkpoint, "verified_input_snapshot", False):
                report["verified_input_snapshot"] = True

    probes = bind_warmups(plan, backend, package.warmups if package else None)
    receipt = package.receipt if package is not None else None
    activation = WorkerActivation(plan, backend, checkpoint, receipt, probes, encoder)
    return activation, activation.load_reply(report)
