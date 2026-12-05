"""Activate a resolved plan in the Python worker before it serves a session."""


def activate(plan, load, prepare_runner, checkpoint_factory):
    plan.pop("_fixed_device_receipt", None)
    selected = plan.get("stage_bindings")
    # The factory and binder receive mutable package inputs. Retain the host's selection.
    expected = None if selected is None else {stage: slots.copy() for stage, slots in selected.items()}
    backend = load(plan)
    if expected is not None:
        bind = getattr(backend, "bind_stages", None)
        if expected and not callable(bind):
            raise ValueError("package must implement bind_stages for the selected providers")
        confirmed = bind(selected) if expected else {}
        if confirmed != expected:
            raise ValueError("worker did not bind the selected stage providers")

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

    return backend, checkpoint, report
