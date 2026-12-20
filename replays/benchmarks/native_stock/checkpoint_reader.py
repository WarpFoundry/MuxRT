"""Compare two built plugin trees on local checkpoints without copying weights."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns


MODELS = {"whisper": "whisper-tiny", "ddpm": "ddpm-cifar10-32", "sd15": "stable-diffusion-v1-5",
          "omni": "Qwen2.5-Omni-3B", "plain": "SmolLM2-135M-Instruct", "qk-norm": "Qwen3-0.6B"}


def sample(name):
    pcm = base64.b64encode(bytes(32000)).decode()
    if name == "whisper":
        return "transcribe", dict(pcm_base64=pcm)
    if name == "ddpm":
        return "diffuse", dict(steps=3, seed=42)
    if name == "sd15":
        return "text-to-image", dict(prompt="a tree at sunset", steps=2, seed=42)
    data = dict(input_ids=[42, 43, 44, 45], max_new_tokens=8, stop_ids=[])
    if name == "omni":
        rgb = base64.b64encode(bytes([255, 0, 0])*112*112).decode()
        data.update(input_ids=[42, 151655, 43, 151646, 44], attachments=dict(rgb=rgb, pcm=pcm))
    return "generate", data


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def run(folder, name, root, domain, samples=None):
    worker = folder/name/"worker"
    descriptor = folder/name/"plugin.json"
    (root/"plugin.json").write_bytes(descriptor.read_bytes())
    inspection = json.loads(subprocess.check_output([worker, "--inspect", root, descriptor], timeout=90))
    plan = json.loads(json.dumps(inspection["target"]).replace("$device", domain))
    task, payload = sample(name)
    plan.update(id="sample", model="sample", tasks=[task], compute=[domain],
                options=dict(entry=str(root/"worker"), chunk=plan.get("chunk", 128),
                             context=plan.get("context", 1024)))
    peak = sum(plan[k].get(domain, 0) for k in ("resident_mib", "work_mib", "session_mib"))
    with subprocess.Popen([worker], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            row = json.loads(proc.stdout.readline())
            if "ok" not in row:
                raise ValueError((op, row))
            return row["ok"]

        ask("prepare_fixed_pool", domain=domain, peak_mib=peak, outside_pool_mib=192)
        start = perf_counter_ns()
        ask("load", plan=plan)
        ask("fixed_ready", peak_mib={domain: peak})
        if samples is not None:
            samples.append((perf_counter_ns()-start)/1e6)
        ask("open", request=dict(id="1", task=task, input=payload))
        for step in range(1, 513):
            result = ask("tick", id="1")
            if result.get("output") is not None:
                break
        else:
            raise ValueError("unfinished request")
        output = result["output"]
        ask("unload")
    if proc.returncode or not output:
        raise ValueError("worker failed")
    return dict(model=MODELS[name], inspect_sha256=digest(inspection), input_sha256=digest(payload),
                output_sha256=digest(output), steps=step, fields=sorted(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "before", "after"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--profiles", choices=list(MODELS), nargs="+", default=list(MODELS))
    parser.add_argument("--load-pairs", type=int, default=0,
                        help="after initial verification, alternate process order and time load through fixed_ready")
    args = parser.parse_args()
    if args.load_pairs < 0 or args.load_pairs % 2:
        parser.error("expected a nonnegative even pair count")
    gpu, = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).splitlines()
    for name in args.profiles:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (args.models.resolve()/MODELS[name]).iterdir():
                if path.name != "plugin.json":
                    (root/path.name).symlink_to(path)
            before, after = [run(folder, name, root, "cuda:"+gpu) for folder in (args.before, args.after)]
            if before != after:
                raise ValueError((before, after))
            if args.load_pairs:
                samples = {"before": [], "after": []}
                for i in range(args.load_pairs):
                    order = ("before", "after") if i % 2 == 0 else ("after", "before")
                    for label in order:
                        check = run(getattr(args, label), name, root, "cuda:"+gpu, samples[label])
                        if check != before:
                            raise ValueError("checkpoint output changed during paired loading")
                after["load_to_ready_ms"] = samples
            print(json.dumps(after), flush=True)
