"""Bound a real device probe during two repeatable phases of the mixed-workload test."""

import json
from pathlib import Path
import subprocess
import sys
import time

# Each 11 seconds, limit the visible GPU margin for three seconds, then host RAM for two.
PERIOD = 11
GPU_LIMIT = 1024
HOST_LIMIT = 12


def probe(clock, domain, command):
    reading = json.loads(subprocess.check_output(command))
    if clock.exists():
        start, duration = json.loads(clock.read_text())
        elapsed = time.monotonic() - start
        phase = elapsed % PERIOD
        if 0 <= elapsed < duration:
            if domain.startswith("cuda:") and 3 <= phase < 6:
                reading[domain] = min(reading[domain], GPU_LIMIT)
            if domain == "cpu:0" and 7 <= phase < 9:
                reading[domain] = min(reading[domain], HOST_LIMIT)
    print(json.dumps(reading))


if __name__ == "__main__":
    probe(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
