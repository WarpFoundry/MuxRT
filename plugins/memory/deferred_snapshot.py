"""Keep a paused stage's buffer in place until its next writer needs it."""

from contextlib import contextmanager


class DeferredSnapshot:
    """One reusable buffer on a serialized execution stream, private to an activation."""

    def __init__(self, buffer, *, reserve, copy):
        self.buffer = buffer
        self.reserve = reserve
        self.copy = copy
        self.pending = None

    def before_write(self):
        """Preserve the suspended value before replay, restore or another write."""
        if self.pending is not None:
            self.copy(self.pending, self.buffer)
            self.pending = None

    @contextmanager
    def hold(self):
        """Reserve session storage now. Restore on resume and release on close."""
        saved = self.reserve(self.buffer)
        # Two readers may suspend at the same version of the buffer.
        self.before_write()
        self.pending = saved
        try:
            yield saved
            if self.pending is not saved:
                self.before_write()
                self.copy(self.buffer, saved)
        finally:
            if self.pending is saved:
                self.pending = None
