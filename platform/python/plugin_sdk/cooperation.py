"""Cooperative scheduling: long plugin work yields to the host between slices."""

from runtime.cooperation import run_slice, yield_requested

__all__ = ["run_slice", "yield_requested"]
