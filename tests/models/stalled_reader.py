"""Pause the linear fixture's next command after load, on either side of a pipe read."""

import json
import os
from pathlib import Path
import runpy
import sys
import time


def delayed_commands(stream):
    for line in stream:
        command = json.loads(line)
        yield line
        if command["op"] == "load":
            options = command["plan"]["options"]
            # Start the delay when a command is actually available on this pipe.
            stream.buffer.peek(1)
            Path(options["stalled_pid"]).write_text(str(os.getpid()))
            time.sleep(options["before_read_ms"] / 1000)
            following = stream.readline()
            if not following:
                break
            Path(options["read_marker"]).touch()
            time.sleep(options["before_reply_ms"] / 1000)
            yield following


sys.stdin = delayed_commands(sys.stdin)
runpy.run_path(sys.argv[1], run_name="__main__")
