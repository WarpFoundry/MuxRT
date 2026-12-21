"""Audit matched services without using either engine's internal clocks."""
from argparse import ArgumentParser
from vllm_runtime import bf16_kv_bytes
import gzip
import json
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from check_staggered import score
from staggered_panel import burst_panel, four_panel, identity, lookup_panel, quality_rows, schedule_digest, sequence_groups, varied_bursts


def read(root, name):
    path = root / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def measure(panel, trials, width=4):
    costs, output = [], []
    changes = 0
    for case, trial in zip(panel, trials, strict=True):
        if width not in (1, 2, 4) or len(case) != width or any(count != 64 for _, count in case):
            raise ValueError("unexpected workload")
        short, long = trial["1"], trial["64"]
        if not 0 < short["ns"] < long["ns"]:
            raise ValueError("invalid wall times")
        for (_, n), single, full in zip(case, short["tokens"], long["tokens"], strict=True):
            if len(single) != 1 or len(full) != n:
                raise ValueError("incomplete output")
            changes += single != full[:1]
            output.append(full)
        costs.append((short["ns"], long["ns"] - short["ns"], long["ns"]))
    counts = (sum(len(ids) for case in panel for ids, _ in case), len(output)*63, len(output)*64)
    rates = [n*1e9/sum(times) for n, times in zip(counts, zip(*costs), strict=True)]
    return rates, costs, output, changes


def measure_stream(panel, trials, width=4, single=None):
    costs, output = [], []
    early = 0
    if single is not None and len(single) != len(panel):
        raise ValueError("missing isolated bursts")
    for i, (case, rows) in enumerate(zip(panel, trials, strict=True)):
        if (len(case) not in (1, 2, 3, 4) or (width is not None and len(case) != width)
                or any(count != 64 for _, count in case)):
            raise ValueError("unexpected workload")
        for (_, n), row in zip(case, rows, strict=True):
            times = row["ns"]
            if (len(times) != n or len(row["tokens"]) != n
                    or any(type(t) is not int or t <= 0 for t in times)
                    or any(type(token) is not int or token < 0 for token in row["tokens"])
                    or any(a >= b for a, b in zip(times, times[1:]))):
                raise ValueError("invalid delivery stream")
            output.append(row["tokens"])
        ready = max(row["ns"][0] for row in rows)
        end = max(row["ns"][-1] for row in rows)
        if min(row["ns"][-1] for row in rows) <= ready:
            raise ValueError("no common decode window")
        overlap = sum(t <= ready for row in rows for t in row["ns"][1:])
        early += overlap
        first = ready
        if single is not None:
            for slot, (probe, row) in enumerate(zip(single[i], rows, strict=True)):
                if probe["tokens"] != row["tokens"][:1] or type(probe["tokens"][0]) is not int:
                    raise ValueError(f"first token mismatch at burst {i}, slot {slot}: "
                                     f"isolated {probe['tokens']}, stream {row['tokens'][:1]}")
                if len(probe["ns"]) != 1 or type(probe["ns"][0]) is not int or probe["ns"][0] <= 0:
                    raise ValueError(f"invalid isolated time at burst {i}, slot {slot}")
            first = max(probe["ns"][0] for probe in single[i])
        costs.append((first, end-ready, end, len(case)*63-overlap))
    counts = (sum(len(ids) for case in panel for ids, _ in case), sum(c[3] for c in costs), len(output)*64)
    rates = [n*1e9/sum(c[i] for c in costs) for i, n in enumerate(counts)]
    return rates, costs, output, early


def restore_order(order, values):
    if sorted(order) != list(range(len(values))):
        raise ValueError("invalid request permutation")
    return [value for _, value in sorted(zip(order, values, strict=True))]


def varied_metrics(panel, trials, order):
    arrivals = restore_order(order, [row["ns"][0] for rows in trials for row in rows])
    waits = [sum(arrivals[j::2])/len(arrivals[j::2])/1e6 for j in (0, 1)]
    rates = {}
    for width in range(1, 5):
        cases, rows = zip(*((case, group) for case, group in zip(panel, trials, strict=True)
                            if len(case) == width))
        rates[width] = measure_stream(cases, rows, width)[0][:2]
    return waits, rates


def relative_gains(stock, native):
    ratios = [x/y for x, y in zip(stock, native, strict=True)]
    if len(ratios) == 4:
        # The two streams may emit different token counts after all rows start.
        ratios[1] /= ratios.pop()
    return [100*(r-1) for r in ratios]


def leave_one_out(stock, native):
    """Paired deletion sensitivity only. Keep every burst in the target check."""
    pairs = list(zip(stock, native, strict=True))
    if len(pairs) < 2:
        raise ValueError("need at least two paired bursts")

    def remaining(rows):
        totals = tuple(map(sum, zip(*rows, strict=True)))
        for row in rows:
            yield [a-b for a, b in zip(totals, row, strict=True)]

    left, right = zip(*pairs)
    samples = [relative_gains(a, b) for a, b in zip(remaining(left), remaining(right), strict=True)]
    return [(min(values), max(values)) for values in zip(*samples, strict=True)]


def intervals(stock, native):
    # Use the same sampled bursts for both engines. This quantifies variation
    # across prompts in this run only, not drift between hardware runs.
    random = Random(42)
    pairs = list(zip(stock, native, strict=True))
    samples = []
    for _ in range(4000):
        a, b = zip(*random.choices(pairs, k=len(pairs)))
        samples.append(relative_gains(map(sum, zip(*a)), map(sum, zip(*b))))
    return [(sorted(s)[100], sorted(s)[3899]) for s in zip(*samples)]


def verify_generation_plan(run, config):
    """Require the measured service to use the paged BF16 plan for this checkpoint."""
    heads = config["num_key_value_heads"]
    dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    group = dict(kind="paged_kv", layers=config["num_hidden_layers"], page_tokens=16,
                 bytes_per_token=4*heads*dim, bytes_per_seq=0, dtype="bf16",
                 format=f"dense-paged-v1-{heads}x{dim}")
    if run.get("state_spec") != dict(groups=[group]):
        raise ValueError("incorrect BF16 generation state layout")

    def phase(op, edges):
        node = dict(id="turn", op=op, inputs=[], reads=["kv"], write="kv")
        return dict(nodes=[node], next=edges, terminal=True)

    phases = dict(prefill=phase("paged.prefill.balanced", ["prefill", "decode"]),
                  decode=phase("paged.decode.budgeted", ["decode"]))
    expected = dict(version=1, states=dict(kv=dict(group=0, recovery="replay")),
                    tasks=dict(generate=dict(entry="prefill", phases=phases)))
    if run.get("execution_plan") != expected:
        raise ValueError("missing or different budgeted generation plan")


def verify(run, expected, engine, mode, kv_bytes=576*1024*1024, *, max_tokens=64):
    if run["engine"] != engine or any(run[k] != v for k, v in expected.items()):
        raise ValueError("engine, checkpoint, hardware or workload mismatch")
    if engine == "muxrt":
        if (run["sessions"], run["context"]) != (4, 1024):
            raise ValueError("invalid native capacity")
        if any(key in run for key in ("paged_kv_dtype", "paged_kv_bytes", "paged_accumulation", "paged_logits_dtype", "paged_activation_dtype")):
            if (mode != "bf16" or run["bf16_reduction"] is not None or
                    run.get("paged_kv_dtype") != "BF16" or run.get("paged_kv_bytes") != kv_bytes or
                    run.get("paged_accumulation") != "FP32" or
                    run.get("paged_activation_dtype", "FP32") not in ("BF16", "FP32") or
                    ("paged_logits_dtype" in run and run["paged_logits_dtype"] not in ("FP32", "BF16"))):
                raise ValueError("invalid native paged BF16 configuration")
        elif mode == "bf16" and run["bf16_reduction"] != "full":
            raise ValueError("expected full BF16 reduction")
    elif engine == "sglang":
        cfg = run["runtime"]
        settings = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                        max_len=1024, capacity=4096, block_size=16, prefix=False, speculative=False,
                        sequences=4, temperature=0, ignore_eos=True, world_size=1, skip_tokenizer=True,
                        stream_interval=1, quantization=None, bf16_reduced=False)
        if (mode != "bf16" or not cfg.get("attention") or cfg.get("tied_head_equal", True) is not True or
                any(k not in cfg or cfg[k] != v for k, v in settings.items())):
            raise ValueError("SGLang runtime mismatch")
    else:
        cfg = run["runtime"]
        settings = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                        max_len=1024, kv_bytes=kv_bytes, block_size=16, blocks=256,
                        prefix=False, speculative=False, sequences=4, temperature=0, ignore_eos=True,
                        tp=1, pp=1, dp=1, max_tokens=max_tokens,
                        quantization=None if mode == "bf16" else "compressed-tensors")
        if any(cfg[k] != v for k, v in settings.items()):
            raise ValueError("vLLM runtime mismatch")
        if mode == "bf16" and cfg["reduction"]["bf16_reduced"] is not False:
            raise ValueError("unexpected vLLM reduction")


def matched_head(run):
    # Older paged deployments did not report output precision. Keep the
    # timing history readable without granting an unverified comparison.
    return "paged_kv_dtype" not in run or run.get("paged_logits_dtype") == "BF16"


def verify_panel_output(engine, output):
    # Timing a collapsed reference would let a broken service set a zero
    # quality bar for the entire multi-task panel.
    if not any(token != 0 for row in output for token in row):
        raise ValueError(f"{engine} produced only token ID 0 across the entire panel")


def token_differences(left, right, stops):
    def answer(tokens):
        for index, token in enumerate(tokens):
            if token in stops:
                return tokens[:index]
        return tokens
    full = visible = 0
    for a, b in zip(left, right, strict=True):
        full += a != b
        visible += answer(a) != answer(b)
    return full, visible


def check_budget(run, budget):
    if budget is None:
        if "gpu_memory" in run or "native_limit_mib" in run:
            raise ValueError("provide --budget-mib for monitored runs")
        return True
    memory = run.pop("gpu_memory", {})
    if (budget <= 0 or memory.get("budget_mib") != budget or memory.get("interval_ms") != 20
            or type(memory.get("active_samples")) is not int or memory["active_samples"] < 2
            or type(memory.get("peak_bytes")) is not int or memory["peak_bytes"] <= 0):
        raise ValueError("missing or inconsistent process memory samples")
    if run["engine"] == "muxrt" and run.get("native_limit_mib") != budget:
        raise ValueError("native plan did not apply the budget")
    print(run["engine"], "sampled peak MiB", round(memory["peak_bytes"]/2**20, 2),
          "budget MiB", budget, "active samples", memory["active_samples"])
    return memory["peak_bytes"] <= budget * 2**20


def meets_engine_target(base, actual, peaks):
    """Compare point estimates before display rounding, in one launch order."""
    return (actual[0] >= base[0] and actual[1] >= base[1]
            and peaks[1] <= peaks[0])


def measurement_window(starts, single, trials):
    """Reconstruct the measured interval from one host's perf_counter_ns clock."""
    if (not isinstance(starts, dict) or not trials or not isinstance(single, list)
            or len(single) != len(trials) or any(not isinstance(starts.get(k), list)
            or len(starts[k]) != len(trials) for k in ("single", "trials"))):
        raise ValueError("missing burst clocks")
    first = end = None
    for i in range(len(trials)):
        steps = (("single", single[i]), ("trials", trials[i]))
        for key, rows in (steps if i % 2 == 0 else reversed(steps)):
            start = starts[key][i]
            if type(start) is not int or start < 0 or (end is not None and start < end):
                raise ValueError("overlapping or misordered isolated bursts")
            if first is None:
                first = start
            elapsed = [row["ns"][-1] for row in rows]
            if not elapsed or any(type(t) is not int or t <= 0 for t in elapsed):
                raise ValueError("invalid burst duration")
            end = start + max(elapsed)
    return first, end


def verify_order(windows):
    """Both comparisons need independent, non-overlapping measurement windows."""
    (base, native), (reverse_base, reverse_native) = windows
    if base[1] > native[0] or reverse_native[1] > reverse_base[0]:
        raise ValueError("reference must run first in one pair and last in the other")
    if native[1] > reverse_native[0] and reverse_base[1] > base[0]:
        raise ValueError("comparison pairs overlap or reuse measurements")


def correct_answers(tokenizer, output, lookups, sequence_profile):
    correct = set()
    for tokens, task in zip(output, lookups, strict=True):
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
        if sequence_profile:
            answer = answer.replace(", ", ",")
        if answer == task["answer"]:
            correct.add(task["id"])
    return correct


def compare(root, model, mode, seed, stream=False, lookup_only=False, width=4, sequence_profile=None, budget=None,
            isolate_first=False, engine_target=False, sglang=False, completion_slack_pct=None, check_order=False,
            single_profile=False, observations=None, require_generation_plan=False, prefer_memory=False):
    if require_generation_plan and mode != "bf16":
        raise ValueError("generation plan audit requires BF16")
    if prefer_memory and completion_slack_pct is None:
        raise ValueError("--prefer-memory requires --completion-slack-pct")
    if single_profile and completion_slack_pct is None:
        raise ValueError("--single-profile requires --completion-slack-pct")
    if check_order and not isolate_first:
        raise ValueError("--check-order requires --isolate-first")
    if engine_target and (budget is None or not isolate_first):
        raise ValueError("--engine-target requires --budget-mib and --isolate-first")
    stream = stream or isolate_first
    if lookup_only and sequence_profile:
        raise ValueError("choose one panel")
    config = json.loads((model / "config.json").read_text())
    kv_bytes = bf16_kv_bytes(config, 4)
    quant = config.get("quantization_config")
    if mode == "bf16":
        if quant or config.get("dtype", config.get("torch_dtype")) != "bfloat16":
            raise ValueError("expected unquantized BF16")
    elif (not quant or quant.get("format") != "nvfp4-pack-quantized"
          or quant.get("kv_cache_scheme") or quant.get("sparsity_config")):
        raise ValueError("expected NVFP4 with unquantized KV and no sparsity")
    if sequence_profile:
        panel, lookups = sequence_groups(model, sequence_profile, seed)
    elif lookup_only:
        panel, lookups = lookup_panel(model, seed)
    else:
        panel = four_panel(model, seed)
        tasks = quality_rows(model, quality_seed=seed)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    if width is None:
        if not stream or lookup_only or sequence_profile:
            raise ValueError("varying width requires the mixed streaming panel")
        panel, order = varied_bursts(panel)
    else:
        panel = burst_panel(panel, width)
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(panel))
    windows = []
    configs = {}
    passed = True
    for tag in (mode, mode + "-reverse"):
        results = []
        windows.append([])
        sequences = []
        peaks = []
        within_budget = True
        for engine in ("sglang" if sglang else "vllm", "muxrt"):
            run = read(root, tag + "-" + engine)
            if engine == "muxrt" and completion_slack_pct is not None:
                from profile_layouts import verify_selection
                verify_selection(read(root, "calibration"), run["layout_timing"], run["layout"],
                                 slack=completion_slack_pct, single_profile=single_profile,
                                 prefer_memory=prefer_memory, profile=run.get("profile"),
                                 resident_mib=run.get("resident_mib"))
            trials = run.pop("trials")
            if ("single" in run) != isolate_first:
                raise ValueError("isolated first-output mode mismatch")
            single = run.pop("single") if isolate_first else None
            # Monotonic CUPTI window origins vary across process launches.
            starts = run.pop("starts", None)
            if isolate_first and not isinstance(single, list):
                raise ValueError("missing isolated bursts")
            verify(run, expected, engine, mode, kv_bytes)
            if require_generation_plan and engine == "muxrt":
                verify_generation_plan(run, config)
            memory = run.get("gpu_memory")
            within_budget &= check_budget(run, budget)
            if engine_target:
                peaks.append(memory["peak_bytes"])
            if configs.setdefault(engine, run) != run:
                raise ValueError("configuration changed between orders")
            metrics = measure_stream(panel, trials, width, single) if stream else measure(panel, trials, width)
            if check_order:
                windows[-1].append(measurement_window(starts, single, trials))
            rates, costs, output, changes = metrics
            if engine_target:
                verify_panel_output(engine, output)
            if width is None:
                output = restore_order(order, output)
                waits, by_width = varied_metrics(panel, trials, order)
                print(tag, engine, "short/long mean TTFT ms", [round(t, 2) for t in waits],
                      "stream input/decode by width", {w: [round(v, 2) for v in pair] for w, pair in by_width.items()})
            if stream:
                arrivals = sorted(row["ns"][0] for group in trials for row in group)
                p95 = arrivals[(95*len(arrivals)-1)//100]
                print(tag, engine, "TTFT mean/p95 ms",
                      round(sum(arrivals)/len(arrivals)/1e6, 2), round(p95/1e6, 2))
            if lookup_only or sequence_profile:
                correct = correct_answers(tokenizer, output, lookups, sequence_profile)
                scores = [len(correct)]
            else:
                grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
                correct = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
                scores = list(map(sum, grades))
            sequences.append(output)
            results.append((rates, costs, correct))
            print(tag, engine, "isolated input / stream decode / end-to-end" if isolate_first else "",
                  [round(v, 2) for v in rates], scores,
                  "early decode tokens" if stream else "first token changes", changes)
        (base, stock, required), (actual, native, correct) = results
        if sequence_profile:
            differences = {task["id"]: sum(a != b for a, b in zip(u, v, strict=True))
                           for task, u, v in zip(lookups, *sequences, strict=True) if u != v}
            print(tag, "different token positions by task", differences)
        if budget is not None:
            generation = model / "generation_config.json"
            stop = json.loads(generation.read_text()) if generation.exists() else {}
            eos = stop.get("eos_token_id", config.get("eos_token_id"))
            full, visible = token_differences(*sequences, eos if isinstance(eos, list) else [eos])
            print(tag, "different rows full / before EOS", full, visible)
        gains = [100*(v/b-1) for v, b in zip(actual, base)]
        bounds = intervals(stock, native)
        print("gain %", [round(v, 2) for v in gains],
              "paired 95% intervals", [(round(a, 2), round(b, 2)) for a, b in bounds],
              "lost", sorted(required-correct), "gained", sorted(correct-required))
        passed &= within_budget
        parity = (within_budget and required <= correct and matched_head(configs["muxrt"])
                  and meets_engine_target(base, actual, peaks)) if engine_target else None
        if observations is not None:
            if not (engine_target and check_order and sequence_profile):
                raise ValueError("release observations require timed sequence comparisons")
            observations.append(dict(order=tag, windows=windows[-1], gains=gains,
                                     profile=configs["muxrt"].get("profile"),
                                     resident_mib=configs["muxrt"].get("resident_mib"),
                                     calibrated="layout_timing" in configs["muxrt"],
                                     parity=parity,
                                     peaks=peaks, correct=[len(required),len(correct)],
                                     required_ids=sorted(required), solved_ids=sorted(correct),
                                     lost=sorted(required-correct), gained=sorted(correct-required),
                                     visible_differences=visible, native_tokens=sequences[1],
                                     rates=[base, actual], reference_version=configs["sglang" if sglang else "vllm"]["version"],
                                     host_sha256=configs["muxrt"].get("host_sha256"),
                                     descriptor=configs["muxrt"].get("descriptor"),
                                     loaded=configs["muxrt"].get("loaded"),
                                     worker=configs["muxrt"]["worker"], layout=configs["muxrt"]["layout"],
                                     schedule=expected["schedule"], device=expected["gpu"],
                                     version=configs["muxrt"]["version"]))
        passed &= required <= correct and (engine_target or min(gains[:2]) > 0)
        if engine_target:
            if len(stock) >= 2:
                print("leave-one-burst-out gain ranges %",
                      [(round(a, 2), round(b, 2)) for a, b in leave_one_out(stock, native)])
            if not matched_head(configs["muxrt"]):
                print(tag, "missing or mismatched paged BF16 logits")
                passed = False
            passed &= parity
    if check_order:
        verify_order(windows)
        print("Verified alternating bursts and opposite measurement orders")
    if engine_target:
        print("Both orders meet engine targets:", passed)
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=["bf16", "nvfp4"])
    parser.add_argument("--sglang", action="store_true", help="check SGLang as the BF16 reference")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--isolate-first", action="store_true",
                        help="pair one-output requests with 64-token streams, alternating order")
    widths = parser.add_mutually_exclusive_group()
    widths.add_argument("--vary-width", dest="width", action="store_const", const=None,
                        help="cycle through one to four requests on the mixed streaming panel")
    widths.add_argument("--width", choices=(1, 2, 4), type=int,
                        help="active requests per burst, keeping four slots and the same KV budget")
    parser.set_defaults(width=4)
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--lookup-only", action="store_true")
    panels.add_argument("--sequence-profile", type=Path, help="32 exact-answer prompts using this chat profile")
    parser.add_argument("--seed", type=int, default=408024)
    parser.add_argument("--budget-mib", type=int, help="require both sampled peaks within the common limit")
    parser.add_argument("--completion-slack-pct", type=int,
                        help="verify both native selections against a four-way calibration report")
    parser.add_argument("--prefer-memory", action="store_true",
                        help="verify the minimum resident charge inside the completion tolerance")
    parser.add_argument("--single-profile", action="store_true",
                        help="require a calibration without an alternate storage profile")
    parser.add_argument("--check-order", action="store_true",
                        help="verify recorded burst order on one monotonic host clock")
    parser.add_argument("--require-generation-plan", action="store_true",
                        help="verify the budgeted decode graph and checkpoint-specific BF16 KV layout")
    parser.add_argument("--engine-target", action="store_true",
                        help="require parity or better for isolated input, decode and sampled peak in each order")
    args = parser.parse_args()
    passed = compare(args.root, args.model, args.mode, args.seed, args.stream, args.lookup_only,
                     args.width, args.sequence_profile, args.budget_mib, args.isolate_first,
                     args.engine_target, args.sglang, args.completion_slack_pct, args.check_order, args.single_profile,
                     require_generation_plan=args.require_generation_plan, prefer_memory=args.prefer_memory)
    raise SystemExit(0 if passed else 1)
