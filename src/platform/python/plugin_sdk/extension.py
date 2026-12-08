"""Errors a plugin raises when the plan or target it was given cannot be served."""

from runtime.extension import IncompatibleTarget, PlanInputMismatch

__all__ = ["IncompatibleTarget", "PlanInputMismatch"]
