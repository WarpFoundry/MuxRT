"""Build a local deployment catalog from actual device headroom and explicit model roots."""

import argparse
import copy
import csv
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def devices():
    with open("/proc/meminfo") as f:
        memory = next(
            int(l.split()[1]) // 1024 for l in f if l.startswith("MemAvailable:")
        )
    result = {"cpu:0": memory}
    if shutil.which("nvidia-smi"):
        cmd = [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            result.update(
                {
                    "cuda:" + uuid.strip(): int(mib.strip())
                    for uuid, mib in csv.reader(p.stdout.splitlines())
                }
            )
    return result


def build(args):
    capacity = devices()
    features = {"cpu:0": [platform.machine(), "cpu"]}
    if len(capacity) > 1:
        probe = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        for id, cc, driver in (
            csv.reader(probe.stdout.splitlines()) if probe.returncode == 0 else []
        ):
            features["cuda:" + id.strip()] = [
                "cuda",
                "sm_" + cc.strip().replace(".", ""),
                "driver_" + driver.strip(),
            ]
    gpu_only = getattr(args, "gpu_only", False)
    if gpu_only and not any(d.startswith("cuda:") for d in capacity):
        raise ValueError("--gpu-only requires a detected CUDA GPU")
    prefix_budget = getattr(args, "prefix_cache_mib", 0)
    if prefix_budget < 0 or (prefix_budget and not (args.kv_page_tokens and args.prefix_share_scope)):
        raise ValueError("prefix reuse needs --kv-page-tokens and --prefix-share-scope")
    initial_pool = getattr(args, "kv_initial_mib", None)
    if initial_pool is not None and (not args.kv_page_tokens or not 0 <= initial_pool <= args.kv_pool_mib):
        raise ValueError("initial KV quota requires paging and must lie between zero and the pool ceiling")
    plans = []
    plugins = {"text": dict(program=args.python, args=[str(ROOT / "plugins/qwen/runner.py")])}
    for folder in args.models:
        d = folder.resolve()
        dec = (d / "head.pt").is_file()
        base = d
        extra = {}
        if getattr(args, "chat_template", None):
            extra["chat_template"] = str(args.chat_template.resolve())
        if (d / "adapter_config.json").is_file():
            name = json.loads((d / "adapter_config.json").read_text())[
                "base_model_name_or_path"
            ].split("/")[-1]
            if args.bases is None:
                raise ValueError(f"{d.name} needs --bases containing {name}")
            base = (args.bases / name).resolve()
            if not (base / "source-revision").exists():
                raise ValueError(f"missing verified base {base}")
            extra["adapter"] = str(d)
        c = json.loads((base / "config.json").read_text())
        pooling = d / "1_Pooling/config.json"
        embedding = (c["model_type"] == "bert" and c.get("hidden_size") == 512
                     and c.get("num_hidden_layers") == 4 and c.get("hidden_act") == "gelu"
                     and pooling.exists() and json.loads(pooling.read_text()).get("pooling_mode_cls_token"))
        whisper = (c["model_type"] == "whisper" and c.get("d_model") == 384
                   and c.get("vocab_size") == 51865 and c.get("num_mel_bins") == 80)
        if embedding or whisper:
            task = "embedding" if embedding else "asr"
            plugins[task] = dict(program=args.python, args=[str(ROOT / "plugins/small_gpu/worker.py")])
            cuda_devices = [device for device in capacity if device.startswith("cuda:")]
            if not cuda_devices:
                raise ValueError(f"{d.name} needs a CUDA GPU")
            for device in cuda_devices:
                plans.append(dict(id=f"{d.name}@{device}", model=d.name, tasks=[task],
                                  plugin=task, requires={device: features.get(device, [])},
                                  compute=[device], context=c["max_position_embeddings"] if embedding else c["max_target_positions"], chunk=1,
                                  resident_mib={device: 640, "cpu:0": 1024},
                                  session_mib={device: 32, "cpu:0": 16}, work_mib={device: 256},
                                  options=dict(weights=str(d), architecture_module=str(ROOT / "plugins/small_gpu" /
                                      ("bge.py" if embedding else "whisper.py")))))
                if whisper:
                    plans[-1]["tasks"].append("asr-stream")
                    plans[-1]["phase_work_mib"] = {"asr_decode": {device: 64}}
            continue
        text = c.get("text_config", c)
        if text["model_type"] != "qwen3_5_text":
            raise ValueError("unsupported checkpoint " + str(d))
        big = text["hidden_size"] >= 5000
        for device in capacity:
            cpu = device.startswith("cpu:")
            if gpu_only and cpu:
                continue
            # Published capacity budgets are conservative deployment estimates, in MiB.
            # CPU mapped weights can be reclaimed. Bound the resident working set.
            keep = (
                (1536 if cpu else 9000)
                if big
                else (1200 if text["hidden_size"] <= 1024 else 7900)
            )
            reserve = {device: keep + 512}
            if not cpu:
                # Include the host-side tensor library, mappings, and shard staging in GPU plans.
                reserve["cpu:0"] = (
                    4608 if big else (2560 if text["hidden_size"] <= 1024 else 3328)
                )
            p = dict(
                id=d.name + "@" + device.split(":")[0] + "-" + device.split(":", 1)[1],
                model=d.name,
                tasks=["classify"] if dec else ["chat", "next-token"],
                plugin="text",
                requires={device: features.get(device, [])},
                compute=[device],
                resident_mib=reserve,
                session_mib={device: 512 if big else 160},
                work_mib={device: 2048 if big else 700},
                load_ms=1000,
                step_ms=500 if cpu else 50,
                context=args.context,
                chunk=args.chunk,
                options=dict(
                    weights=str(base),
                    tokenizer=str(d),
                    library=str(ROOT / "build/edge_native.so"),
                    keep_mib=keep,
                    threads=args.threads,
                    **extra,
                ),
            )
            width = getattr(args, "kv_page_tokens", 0)
            if width and not cpu:
                pool = args.kv_pool_mib
                if pool <= 0:
                    raise ValueError("KV page pool must have a positive budget")
                initial = pool if initial_pool is None else initial_pool
                p["resident_mib"][device] += initial
                if initial < pool:
                    p["cache_growth_mib"] = {device: pool - initial}
                p["options"].update(kv_page_tokens=width, kv_pool_mib=pool)
                if prefix_budget:
                    p["resident_mib"][device] += prefix_budget
                    p["options"].update(prefix_cache_mib=prefix_budget, prefix_share_scope=args.prefix_share_scope)
            if not dec and args.decode_batch > 1:
                p["decode_batch"] = args.decode_batch
                p["work_mib"][device] *= args.decode_batch
            if dec:
                p["options"]["head"] = str(d / "head.pt")
            plans.append(p)
            gpu_layers = getattr(args, "gpu_layers", None)
            layers = len(text["layer_types"])
            if gpu_layers is not None and not cpu:
                if not 0 < gpu_layers < layers:
                    raise ValueError("--gpu-layers must split the model")
                mixed = copy.deepcopy(p)
                mixed["id"] += "-mixed"
                mixed["compute"].append("cpu:0")
                mixed.pop("cache_growth_mib", None)  # Mixed plans retain a fixed GPU pool.
                cpu_cache = min(1536, max(128, keep * (layers - gpu_layers) // layers))
                gpu_cache = max(128, keep * gpu_layers // layers)
                mixed["options"].update(
                    placement=["cpu"] * (layers - gpu_layers) + ["cuda"] * gpu_layers,
                    keep_mib={"cpu": cpu_cache, "cuda": gpu_cache},
                )
                mixed["resident_mib"] = {
                    device: gpu_cache + 512 + p["options"].get("kv_pool_mib", 0) + prefix_budget,
                    "cpu:0": cpu_cache + reserve["cpu:0"] + prefix_budget,
                }
                mixed["session_mib"]["cpu:0"] = mixed["session_mib"][device]
                mixed["work_mib"]["cpu:0"] = mixed["work_mib"][device]
                plans.append(mixed)
    plans.sort(key=lambda p: p["compute"][0].startswith("cpu"))
    return dict(
        version=1,
        live_probe=True,
        devices=capacity,
        features=features,
        plugins=plugins,
        plans=plans,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--bases", type=Path)
    p.add_argument(
        "--chat-template",
        type=Path,
        help="optional deployment template, applied to messages and tools by the model tokenizer",
    )
    p.add_argument("--context", type=int, default=512)
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--gpu-only", action="store_true", help="emit only CUDA compute plans; retain host memory accounting")
    placement.add_argument(
        "--gpu-layers", type=int, help="add a mixed plan with the final N layers on GPU"
    )
    p.add_argument("--kv-page-tokens", type=int, choices=(8, 16, 32, 64), help="enable paged CUDA full attention")
    p.add_argument("--kv-pool-mib", type=int, default=32, help="per-instance physical KV page budget")
    p.add_argument("--kv-initial-mib", type=int, help="initial single-GPU KV quota; later steps request additional MiB")
    p.add_argument("--prefix-cache-mib", type=int, default=0, help="cap retained hybrid prefix snapshots")
    p.add_argument("--prefix-share-scope", help="trusted deployment group allowed to share this instance")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument(
        "--decode-batch",
        type=int,
        default=1,
        help="max simultaneous greedy decode rows; reserve work memory for the batch",
    )
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(build(a), ensure_ascii=False, indent=2))
