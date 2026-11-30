"""Deployment plans for the Qwen 3.5 text tower and compatible decision adapters."""
import copy
import hashlib
import json

from plugins.models.qwen.layout import (
    TensorIndex,
    describe as describe_layers,
    max_input_positions,
    memory_plan,
    page_capacity_error,
    paged_session_mib,
    resolve_storage,
    schema_id,
)


def describe(d, args, capacity, features, root):
    if not (d / "config.json").exists() and not (d / "adapter_config.json").exists():
        return None
    gpu_only = getattr(args, "gpu_only", False)
    plans = []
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
    prefix_budget = getattr(args, "prefix_cache_mib", 0)
    host_prefix = getattr(args, "prefix_host_mib", 0)
    min_hits = getattr(args, "prefix_host_min_hits", None)
    if min_hits is not None and (not host_prefix or min_hits < 0):
        raise ValueError("prefix-host-min-hits requires a host prefix budget and a nonnegative threshold")
    if host_prefix < 0 or (host_prefix and not prefix_budget):
        raise ValueError("prefix-host-mib requires a device prefix cache and nonnegative host budget")
    interval = getattr(args, "prefix_checkpoint_tokens", 0)
    if interval < 0 or (interval and not prefix_budget):
        raise ValueError("prefix-checkpoint-tokens requires a prefix cache and a nonnegative interval")
    if prefix_budget < 0 or (prefix_budget and not (args.kv_page_tokens and args.prefix_share_scope)):
        raise ValueError("prefix reuse needs --kv-page-tokens and --prefix-share-scope")
    initial_pool = getattr(args, "kv_initial_mib", None)
    if initial_pool is not None and (not args.kv_page_tokens or not 0 <= initial_pool <= args.kv_pool_mib):
        raise ValueError("initial KV quota requires paging and must lie between zero and the pool ceiling")
    text = c.get("text_config", c)
    if text.get("model_type") != "qwen3_5_text":
        return None
    variant = getattr(args, "variant", None)
    if variant:
        if extra.get("adapter"):
            raise ValueError("the Qwen adapter requires a plain base model for a variant")
        extra["variant"] = str(variant.resolve())
    index = TensorIndex(base, variant)
    layout = describe_layers(text, index)
    kv_format = getattr(args,"kv_format","native")
    if kv_format != "native" and not args.kv_page_tokens:
        raise ValueError("INT8 KV requires --kv-page-tokens")
    big = text["hidden_size"] >= 5000
    for device in capacity:
        if not device.startswith(("cuda:","cpu:")) or device not in features:
            continue
        cpu = device.startswith("cpu:")
        if (gpu_only or kv_format != "native") and cpu:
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
            resident_mib=reserve.copy(),
            session_mib={device: 512 if big else 160},
            work_mib={device: 2048 if big else 700},
            load_ms=1000,
            step_ms=500 if cpu else 50,
            context=args.context,
            chunk=args.chunk,
            options=dict(
                weights=str(base),
                tokenizer=str(d),
                library=str(root / "build/muxrt_native.so"),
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
            p["options"].update(kv_page_tokens=width, kv_pool_mib=pool, kv_format=kv_format)
            if host_prefix:
                p["resident_mib"]["cpu:0"] += host_prefix
                p["options"]["prefix_host_mib"] = host_prefix
                p["options"]["prefix_host_min_hits"] = 1 if min_hits is None else min_hits
            if prefix_budget:
                p["resident_mib"][device] += prefix_budget
                if interval:
                    p["options"]["prefix_checkpoint_tokens"] = interval
                p["options"].update(prefix_cache_mib=prefix_budget, prefix_share_scope=args.prefix_share_scope)
        if not dec and args.decode_batch > 1:
            p["decode_batch"] = args.decode_batch
            single = p["work_mib"][device]
            p["batch_work_mib"] = [{device: single * n} for n in range(1, args.decode_batch + 1)]
            p["work_mib"][device] = single * args.decode_batch
        if dec:
            p["options"]["head"] = str(d / "head.pt")
        if variant:
            p["id"] += "@" + str(variant.resolve().name) + "-" + hashlib.sha256(str(variant.resolve()).encode()).hexdigest()[:10]
        plans.append(p)
        gpu_layers = getattr(args, "gpu_layers", None)
        layers = len(text["layer_types"])
        if gpu_layers is not None and not cpu:
            if not 0 < gpu_layers < layers:
                raise ValueError("--gpu-layers must split the model")
            mixed = copy.deepcopy(p)
            mixed["id"] += "-mixed"
            mixed["compute"].append("cpu:0")
            mixed["options"].pop("prefix_host_mib", None)
            mixed["options"].pop("prefix_host_min_hits", None)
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
            for budget in mixed.get("batch_work_mib", []):
                budget["cpu:0"] = budget[device]
            plans.append(mixed)
    eligible, rejected = [], {}
    for plan in plans:
        gpu = plan["compute"][0]
        kinds = plan["options"].get("placement", [gpu.split(":")[0]] * len(layout))
        domains = [gpu if kind == "cuda" else "cpu:0" for kind in kinds]
        page_width = plan["options"].get("kv_page_tokens",0)
        try:
            effective = resolve_storage(layout, domains, page_width, kv_format)
        except ValueError as exc:
            rejected[plan["id"]] = str(exc)
            continue
        plan["options"]["state_schema_sha256"] = schema_id(effective)
        costs = memory_plan(effective, domains, plan["context"], page_width)
        if reason := page_capacity_error(costs, plan["options"].get("kv_pool_mib", 0)):
            rejected[plan["id"]] = reason
            continue
        if "next-token" in plan["tasks"]:
            limit = max_input_positions(costs, plan["context"], page_width, plan["options"].get("kv_pool_mib", 0))
            plan["input_max_items"] = {"next-token": {"/input_ids": limit}}
        for domain, amount in costs.items():
            if page_width and plan["compute"] == [domain] and domain.startswith("cuda:"):
                plan["session_mib"][domain] = paged_session_mib(
                    effective, amount["session_state_bytes"], plan["context"],
                    plan["chunk"], text["hidden_size"], decision=dec,
                )
            else:
                required_mib = (amount["session_state_bytes"] + 1048575) // 1048576
                plan["session_mib"][domain] = max(plan["session_mib"].get(domain, 0), required_mib)
        plan["lazy_session_domains"] = list(plan["session_mib"])
        eligible.append(plan)
    workers = {"text": dict(program=args.python, args=[str(root / "src/plugins/models/qwen/runner.py")],
                        profile_identity_args=[str(root / "src/runtime/python_identity.py")])}
    return (workers, eligible, rejected) if rejected else (workers, eligible)
