"""Compare the installed NVML probe against driver tools on a single idle Linux GPU."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns


def measure(command, env=None):
    before = perf_counter_ns()
    output = subprocess.check_output(command, text=True, env=env, timeout=5)
    return output.strip(), (perf_counter_ns()-before)/1e6


def check(binary):
    env = dict(os.environ, PATH="/nonexistent")

    def sample(mode, *args):
        return json.loads(measure([binary, mode, *args], env)[0])

    fields = "uuid,name,compute_cap,driver_version,memory.total,memory.reserved"
    row, = measure(["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"])[0].splitlines()
    uuid, name, cc, driver, total, reserved = map(str.strip, row.split(","))
    key = "cuda:"+uuid
    arch = "sm_"+cc.replace(".", "")
    profile = sample("fingerprint", uuid)
    cuda = measure(["nvidia-smi"])[0].split("CUDA Version:")[1].split()[0]
    assert profile == dict(arch=arch, driver=driver, runtime="cuda-"+cuda, device=name,
                           memory_mib=total, vendor="nvidia")
    device = sample("inventory")[key]
    assert device["arch"] == arch and device["driver"] == driver
    assert abs(device["capacity"]-(int(total)-int(reserved))) <= 1
    assert sample("health") == {key: {"ready": True}}

    times = {"driver_cli": [], "probe": []}
    gaps = []
    for i in range(21):
        pair = {}
        for arm in (("probe", "driver_cli") if i%2 else ("driver_cli", "probe")):
            if arm == "probe":
                text, ms = measure([binary, "free"], env)
                pair[arm] = json.loads(text)[key]
            else:
                text, ms = measure(["timeout", "--kill-after=0.2s", "--", "2s", "nvidia-smi",
                                    "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"])
                gpu, free = text.split(",")
                assert gpu == uuid
                pair[arm] = int(free)
            if i:
                times[arm].append(round(ms, 3))
        gaps.append(abs(pair["probe"]-pair["driver_cli"]))
        assert 0 < pair["probe"] <= device["capacity"]
    print(json.dumps(dict(profile=profile, capacity_mib=device["capacity"], free_delta_mib=gaps,
                          elapsed_ms=times, median_ms={k: median(v) for k, v in times.items()})))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary.resolve())
