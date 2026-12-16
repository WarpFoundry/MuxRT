"""Audit all matched MoE replays, keeping rejected pairs visible."""
from hashlib import sha256
from pathlib import Path
import sys

from check_client_burst import compare, measurement_window, read

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT.parent / "routed/bf16-logits/descriptor.json"
WORKER = "1b759bc339b3110bbf9a02a8d264ca01e549600c86109ec68cf564be3ab956c0"


def verify(model):
    descriptor = sha256(PROFILE.read_bytes()).hexdigest()
    control = read(ROOT / "external", "control")
    if control["worker"] != "63d7911960870c995e985bb5870275e70c090bae624c39ad6a9c5c1a21dfebf5":
        raise ValueError("unexpected control build")

    def signature(run):
        readings = {"starts", "single", "trials", "gpu_memory", "worker"}
        settings = {k: v for k, v in run.items() if k not in readings}
        tokens = [[[row["tokens"] for row in batch] for batch in run[key]]
                  for key in ("single", "trials")]
        return settings, tokens

    expected = signature(control)
    windows = []
    passed = True
    for name, engine in (("vllm-explicit", "vllm"), ("sglang", "sglang"), ("repeat", "vllm")):
        folder = ROOT / "external" / name
        print("Checking", name)
        for tag in ("bf16", "bf16-reverse"):
            native = read(folder, tag + "-muxrt")
            if native["plugin"] != descriptor or native["worker"] != WORKER:
                raise ValueError("unexpected native build or descriptor")
            if signature(native) != expected:
                raise ValueError("native settings or outputs differ from the previous worker")
            reference = read(folder, tag + "-" + engine)
            for run in (native, reference):
                windows.append(measurement_window(run["starts"], run["single"], run["trials"]))
            runtime = reference["runtime"]
            if engine == "sglang" and runtime.get("tied_head_equal") is not True:
                raise ValueError("SGLang tied head verification missing")
            if engine == "vllm" and runtime.get("moe_backend") != "triton":
                raise ValueError("unexpected vLLM MoE backend")
        try:
            passed &= compare(folder, model, "bf16", 20261229, isolate_first=True,
                              sequence_profile=PROFILE, budget=6144, engine_target=True,
                              check_order=True, sglang=engine == "sglang")
        except ValueError as exc:
            print("Rejected", name, exc)
            passed = False
            continue
    windows.sort()
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("reused or overlapping measurements")
    print("All native outputs match. All external pairs passed:", passed)
    return passed


if __name__ == "__main__":
    sys.exit(not verify(Path(sys.argv[1])))
