"""Worker-local session state and cooperative model execution."""


def batch_row(row, *, step=False):
    if isinstance(row, dict):
        if "error" in row and "ok" not in row:
            return row
        if "error" not in row and "ok" in row and (not step or isinstance(row["ok"], dict)):
            return row
    return {"error": "model returned an invalid batch result row", "error_kind": "model_output_error"}


class ActiveSession:
    def __init__(self, task, state, sequence=0, boundary=None):
        self.state = state
        self.task = task
        self.sequence = sequence
        self.boundary = boundary

    def release(self):
        state, self.state = self.state, None
        close = getattr(state, "close", None)
        if callable(close):
            close()

    def append(self, chunk):
        if self.boundary is None or chunk["sequence"] != self.sequence:
            raise ValueError(f"expected input sequence {self.sequence} at an input boundary")
        self.state.append(chunk)
        self.sequence += 1
        self.boundary = None

    def step(self, backend, budget_ms=None):
        if self.boundary is not None:
            return dict(phase="input_wait", input_boundary=self.boundary)
        limited = getattr(backend, "step_with_budget", None) if budget_ms is not None else None
        result = limited(self.state, budget_ms) if callable(limited) else backend.step(self.state)
        self.boundary = result.get("input_boundary")
        return result


class WorkerSessions:
    """Own live model state until the worker confirms completion, cancellation or unload."""

    def __init__(self):
        self.by_id = {}

    def open(self, runner, job):
        ident = job["id"]
        if ident in self.by_id:
            raise ValueError("duplicate session")
        self.by_id[ident] = ActiveSession(job["task"], runner.open(job["task"], job["input"]))
        return ident

    def release(self, ident):
        session = self.by_id.pop(ident, None)
        if session is not None:
            session.release()

    def close_all(self):
        for ident in list(self.by_id):
            self.release(ident)

    def restore(self, active, ident, directory, staging_bytes, **options):
        if ident in self.by_id:
            raise ValueError("duplicate session")
        task, state, sequence, boundary, result = active.checkpoint.restore(
            ident, directory, staging_bytes, **options)
        session = self.by_id[ident] = ActiveSession(task, state, sequence, boundary)
        if isinstance(result, dict):
            active.report_session(ident, session, result, restored=True)
        return result

    def tick(self, active, ident, budget):
        try:
            session = self.by_id[ident]
            result = session.step(active.runner, budget)
            if result.get("output") is not None:
                self.release(ident)
            else:
                active.report_session(ident, session, result)
            return result
        except Exception:
            self.release(ident)
            raise

    def step_batch(self, active, ids, budget_ms=None):
        states = [self.by_id[ident] for ident in ids]
        if any(state.boundary is not None for state in states):
            raise ValueError("batched session is waiting for input")
        batch = [state.state for state in states]
        limited = getattr(active.runner, "step_batch_with_budget", None) if budget_ms is not None else None
        rows = limited(batch, budget_ms) if callable(limited) else active.runner.step_batch(batch)
        result = []
        for ident, state, row in zip(ids, states, rows, strict=True):
            row = batch_row(row, step=True)
            if "error" in row or row["ok"].get("output") is not None:
                self.release(ident)
            else:
                state.boundary = row["ok"].get("input_boundary")
            result.append(dict(row, id=ident))

        # Package estimates may consult shared pools. All sibling closes must be visible.
        if active.staging_bound is not None or active.next_work is not None:
            for row in result:
                ident = row["id"]
                if ident in self.by_id:
                    active.report_session(ident, self.by_id[ident], row["ok"])
        return result
