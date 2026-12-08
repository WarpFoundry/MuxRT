"""Compatibility imports for packages using the original ABI 1 adapter path."""

from plugin_sdk.forward import Invocation, ModelOutputError, SingleForward, forward_result

__all__ = ["Invocation", "ModelOutputError", "SingleForward", "forward_result"]
