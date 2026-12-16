"""Check a CUDA deployment after tuning with cooperative yield, pair placement and separate transfers."""
import json
import os
import subprocess
import sys


def check(cli, deployment):
    env = dict(os.environ, MUXRT_CPU_PLACEMENT="pair", MUXRT_COOPERATIVE_YIELD="1")
    env.pop("MUXRT_CUDA_GRAPH_TRANSFERS", None)

    def resolve(**changes):
        data = subprocess.check_output([cli, "resolve", deployment], env={**env, **changes})
        plans = json.loads(data)["plans"]
        return {
            plan["id"]: resolution["layout_timing"]
            for plan in plans
            if "layout_timing" in (resolution := plan["options"]["muxrt_resolution"])
        }

    original = resolve()
    if not original:
        raise ValueError("no matching layout measurements, tune in the reference mode first")
    for name, value in [
        ("MUXRT_COOPERATIVE_YIELD", "0"),
        ("MUXRT_CPU_PLACEMENT", "compact"),
        ("MUXRT_CPU_PLACEMENT", "inherit"),
        ("MUXRT_CUDA_GRAPH_TRANSFERS", "1"),
    ]:
        if resolve(**{name: value}):
            raise ValueError(f"expected a cold cache for {name}={value}, use an isolated cache")
        print(f"{name}={value} cold")
    if resolve(MUXRT_CUDA_GRAPH_TRANSFERS="0") != original or resolve() != original:
        raise ValueError("measurements changed when returning to the original mode")
    print(f"restored {len(original)} measured plan(s)")


if __name__ == "__main__":
    check(*sys.argv[1:])
