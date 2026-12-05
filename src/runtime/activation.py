"""Activate a resolved plan in the Python worker before it serves a session."""

from copy import deepcopy


class DeviceBackedModel:
    """Carry the provider's fixed allocation receipt independently of the mutable plan."""

    def __init__(self, model, receipt):
        self.model = model
        self.receipt = receipt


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
    device_receipt = None
    if isinstance(backend, DeviceBackedModel):
        backend, device_receipt = backend.model, backend.receipt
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

    return backend, checkpoint, report, device_receipt
