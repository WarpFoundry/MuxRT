"""Shared input schedule and identity for asynchronous arrivals."""
from hashlib import file_digest, sha256
import json
import random
import subprocess

from length_panel import prepare
from phase_bench import gpu_fingerprint


def inputs(tokenizer):
    rows = prepare(tokenizer)["rows"]
    return [rows[i]["tokens"] for i in (11, 10)]


def quality_rows(model, *, holdout=False, validation=False, quality_seed=None):
    import sequence_panel
    import warehouse
    if sum((holdout, validation, quality_seed is not None)) > 1:
        raise ValueError("choose one quality panel")
    if not (holdout or validation or quality_seed is not None):
        return sequence_panel.prepare(model, warehouse.PROFILE)["rows"], warehouse.prepare(model)["rows"]*2

    # Keep the original template and scoring, replace every problem instance.
    from tokenizers import Tokenizer
    seed = quality_seed if quality_seed is not None else (20261216 if validation else 190731)
    short = sequence_panel.prepare(model, warehouse.PROFILE, seed=seed)["rows"]
    template = json.loads(warehouse.PROFILE.read_text())
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    rng = random.Random(seed+1)
    long = []
    for i, size in enumerate((48, 64, 80, 96)*8):
        index = rng.randrange(size)
        counts = rng.sample(range(1000), size)
        body = "".join(f"仓库{j:02}有{n:03}箱。\n" for j, n in enumerate(counts))
        text = f"以下是仓库库存记录。\n{body}仓库{index:02}有多少箱？只输出数字。 /no_think"
        prompt = template["prefix"]+text+template["suffix"]
        long.append(dict(id=f"lookup/{i}", answer=f"{counts[index]:03}",
                         tokens=tokenizer.encode(prompt, add_special_tokens=False).ids))
    return short, long


def schedule(model, quality, *, holdout=False, validation=False, quality_seed=None):
    if quality:
        short, long = quality_rows(model, holdout=holdout, validation=validation, quality_seed=quality_seed)
        return [[(a["tokens"], 64), (b["tokens"], 64)] for a, b in zip(short, long, strict=True)]
    if holdout or validation or quality_seed is not None:
        raise ValueError("seeded inputs require quality mode")
    prompts = inputs(sha256((model/"tokenizer.json").read_bytes()).hexdigest())
    return [[(prompts[0], 48), (prompts[1], 8)]]*5


def serial_panel(tokenizer):
    rows = prepare(tokenizer)["rows"]
    return [[(r["tokens"], 64)] for r in rows+rows[::-1]]


def schedule_digest(panel):
    return sha256(json.dumps(panel, separators=(",", ":")).encode()).hexdigest()


def identity(model):
    files = {}
    for path in sorted(model.iterdir()):
        if path.name.endswith((".safetensors", ".json")):
            with path.open("rb") as stream:
                files[path.name] = file_digest(stream, "sha256").hexdigest()
    device, = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True).strip().splitlines()
    return dict(files=files, gpu=[gpu_fingerprint(device)])


def reduction_receipt(target, plan):
    descriptor = (target/"package/plugin.json").read_bytes()
    settings = json.loads(descriptor)
    policy = settings.get("bf16_reduction")
    package = json.loads((target/"package/muxrt_model.json").read_bytes())
    selected = package["targets"]["cuda"]
    if isinstance(selected, list):
        selected, = [p for p in selected if p["profile"] == plan.get("profile")]
    if selected.get("context") != plan.get("context"):
        raise ValueError("plan and plugin contexts differ")
    resolved = selected.get("worker_options", {})
    if resolved.get("bf16_projection_bytes") != plan["options"].get("bf16_projection_bytes"):
        raise ValueError("plan and plugin projection layouts differ")
    if policy == "auto":
        policy = resolved.get("bf16_reduction")
        if policy not in (None, "full"):
            raise ValueError("unexpected automatic reduction policy")
    if plan["options"].get("bf16_reduction") != policy:
        raise ValueError("plan and plugin reduction policies differ")
    result = dict(bf16_reduction=policy, plugin=sha256(descriptor).hexdigest())
    activation = settings.get("paged_activation_dtype", "FP32")
    if activation not in ("BF16", "FP32") or resolved.get("paged_activation_dtype", "FP32") != activation:
        raise ValueError("activation precision differs from the plugin descriptor")
    if "paged_logits_dtype" in settings or "paged_logits_dtype" in resolved:
        dtype = settings.get("paged_logits_dtype", "FP32")
        if dtype not in ("BF16", "FP32") or resolved.get("paged_logits_dtype") != dtype:
            raise ValueError("logits precision differs from the plugin descriptor")
    for key in ("paged_kv_dtype", "paged_kv_bytes", "paged_accumulation", "paged_logits_dtype", "paged_activation_dtype"):
        if key in resolved or key in plan["options"]:
            if key not in resolved or key not in plan["options"] or resolved[key] != plan["options"][key]:
                raise ValueError("plan and plugin paged attention settings differ")
            result[key] = resolved[key]
    if "profile" in selected:
        result["profile"] = selected["profile"]
    post = resolved.get("bf16_post_norm")
    if (post not in (None, "striped", "grouped") or settings.get("bf16_post_norm", post) != post
            or plan["options"].get("bf16_post_norm") != post):
        raise ValueError("plan and plugin post normalization differ")
    if post is not None:
        result["bf16_post_norm"] = post
    if "bf16_opening_limit" in settings:
        result["bf16_opening_limit"] = settings["bf16_opening_limit"]
        result["resolved_opening_limit"] = plan.get("open_batch_expand", {}).get("generate", {}).get("max_items")
    return result


def paired_lengths(tokenizer):
    """Pair opposite lengths and use each prompt once in each arrival role."""
    serial = serial_panel(tokenizer)
    half = len(serial)//2
    if len(serial) != 32 or serial[half:] != serial[:half][::-1]:
        raise ValueError("expected the mirrored 16-prompt serial fixture")
    rows = sorted((r for r, in serial[:half]), key=lambda r: len(r[0]))
    return [[a, b] for a, b in zip(rows, reversed(rows), strict=True)]


def extended_rows(model):
    """One lookup at each length with a 64-token generation budget."""
    from tokenizers import Tokenizer
    import warehouse
    template = json.loads(warehouse.PROFILE.read_text())
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    rng = random.Random(4096)
    rows = []
    for length in (1025, 1536, 2047, 2049, 2560, 3072, 3584, 4032):
        counts = rng.sample(range(1000), (length-40)//10)
        index = rng.randrange(len(counts))
        records = "".join(f"仓库{j:03}有{v:03}箱。\n" for j, v in enumerate(counts))
        text = f"以下是仓库库存记录。\n{records}仓库{index:03}有多少箱？只输出数字。 /no_think"
        ids = tok.encode(template["prefix"]+text+template["suffix"], add_special_tokens=False).ids
        pad = tok.encode("。", add_special_tokens=False).ids
        if len(ids) > length or len(pad) != 1:
            raise ValueError("unexpected lookup tokenization")
        offset = ids.index(tok.encode("仓库").ids[0])
        ids[offset:offset] = pad*(length-len(ids))
        rows.append(dict(tokens=ids, answer=f"{counts[index]:03}"))
    return rows


def extended_panel(model):
    rows = extended_rows(model)
    return [[(r["tokens"], 64)] for r in rows+rows[::-1]]


def four_panel(model, quality_seed):
    if quality_seed is None:
        raise ValueError("four-way replay needs a quality seed")
    pairs = schedule(model, True, quality_seed=quality_seed)
    return [a+b for a, b in zip(pairs[::2], pairs[1::2], strict=True)]


def sequence_groups(model, profile, seed):
    import sequence_panel
    rows = sequence_panel.prepare(model, profile, seed=seed)["rows"]
    prompts = [(row["tokens"], 64) for row in rows]
    return [prompts[i:i+4] for i in range(0, len(prompts), 4)], rows


def burst_panel(groups, width):
    """Vary active requests while retaining prompt order and four provisioned slots."""
    if width not in (1, 2, 4) or not groups or any(len(g) != 4 for g in groups):
        raise ValueError("expected four-request groups and a burst width of 1, 2 or 4")
    return [group[start:start+width] for group in groups for start in range(0, 4, width)]


def varied_bursts(groups):
    """Mix short, long and paired traffic. Return original indices for grading."""
    if len(groups) != 16 or any(len(group) != 4 for group in groups):
        raise ValueError("expected 32 short/long pairs")
    flat = [item for group in groups for item in group]
    pattern = ((0, 2, 4, 6), (1, 3, 5, 7), (8,), (9, 10, 11), (12, 13), (14, 15))
    schedule = []
    for turn in range(4):
        # Reverse the mixed portion on odd turns to alternate solo prompt length.
        indices = list(range(16*turn, 16*(turn+1)))
        if turn % 2:
            indices[8:] = reversed(indices[8:])
        schedule.extend([indices[j] for j in chunk] for chunk in pattern)
    return [[flat[i] for i in chunk] for chunk in schedule], [i for chunk in schedule for i in chunk]


def lookup_panel(model, seed):
    """Rotate the four lookup lengths so each position gets each length twice."""
    _, tasks = quality_rows(model, quality_seed=seed)
    groups = []
    ordered = []
    for i in range(0, len(tasks), 4):
        rows = tasks[i:i+4]
        shift = (i//4) % 4
        rows = rows[shift:] + rows[:shift]
        ordered.extend(rows)
        groups.append([(row["tokens"], 64) for row in rows])
    return groups, ordered
