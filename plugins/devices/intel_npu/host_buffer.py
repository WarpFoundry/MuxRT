"""Borrow a contiguous read-only input address until the synchronous NPU call returns."""

import ctypes as C
from contextlib import contextmanager


class _PyBuffer(C.Structure):
    # CPython's public Py_buffer layout (stable ABI since 3.11).
    _fields_ = [
        ("buf", C.c_void_p),
        ("obj", C.c_void_p),
        ("len", C.c_ssize_t),
        ("itemsize", C.c_ssize_t),
        ("readonly", C.c_int),
        ("ndim", C.c_int),
        ("format", C.c_char_p),
        ("shape", C.POINTER(C.c_ssize_t)),
        ("strides", C.POINTER(C.c_ssize_t)),
        ("suboffsets", C.POINTER(C.c_ssize_t)),
        ("internal", C.c_void_p),
    ]


_acquire = C.pythonapi["PyObject_GetBuffer"]
_acquire.argtypes = [C.py_object, C.POINTER(_PyBuffer), C.c_int]
_acquire.restype = C.c_int
_release = C.pythonapi["PyBuffer_Release"]
_release.argtypes = [C.POINTER(_PyBuffer)]
_release.restype = None


@contextmanager
def read_address(view):
    export = _PyBuffer()
    _acquire(
        view, C.byref(export), 0
    )  # PyBUF_SIMPLE, checked for C contiguity by the caller.
    try:
        yield export.buf
    finally:
        _release(C.byref(export))
