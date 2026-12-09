"""Run a chosen target step program, or the generic operator path when none was admitted.

The executor picks the program at load (``plugin_sdk.step_graphs.choose``); this runner only
executes that choice. ``loader(path)`` turns the admitted program file into a callable
``program(inputs, width, bucket)``; a loader failure records a fallback reason instead of
failing the load. A step with no admitted bucket runs ``step`` operator by operator. Yield
points and the budget stay with the scheduler, which passes ``width`` per step.
"""


class ProgramSteps:
    def __init__(self, choice, step, loader):
        self.choice, self.step = choice, step
        self.program = None
        self.load_error = None
        if choice.chosen:
            try:
                self.program = loader(choice.path)
            except Exception as error:  # an unloadable program falls back, the load does not fail
                self.load_error = f"load_failed: {type(error).__name__}"

    def run(self, inputs, width):
        bucket = self.choice.select(width) if self.program is not None else None
        if bucket is None:
            return self.step(inputs)
        return self.program(inputs, width, bucket)

    def receipt(self):
        receipt = self.choice.receipt()
        if self.load_error is not None:
            receipt.update(program=None, digest=None, buckets=[],
                           fallback_reason=self.load_error)
        return receipt
