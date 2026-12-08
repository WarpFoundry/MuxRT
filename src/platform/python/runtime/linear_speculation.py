"""Compatibility imports for existing ABI 1 decoding packages."""

from plugins.llm.decoding.linear import DenseTarget, LinearDecoder, LinearSession
from plugins.llm.decoding.verification import decode_slice, greedy_commit

__all__ = ['DenseTarget', 'LinearDecoder', 'LinearSession', 'decode_slice', 'greedy_commit']
