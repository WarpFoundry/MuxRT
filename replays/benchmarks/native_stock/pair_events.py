"""Record two simultaneous requests against one shared clock."""
import json
from time import perf_counter_ns


def external_pair(llm, params, jobs):
    engine = llm.llm_engine
    records = {j["id"]: dict(id=j["id"], tokens=[], us=[]) for j in jobs}
    start = perf_counter_ns()
    for job in jobs:
        engine.add_request(job["id"], {"prompt_token_ids": job["input"]["input_ids"]}, params)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        active = sum(bool(out.outputs[0].token_ids) for out in outputs)
        for output in outputs:
            elapsed = (perf_counter_ns()-start)/1000
            delta = output.outputs[0].token_ids
            if delta:
                token, = delta
                row = records[output.request_id]
                row.setdefault("widths", []).append(active)
                row["tokens"].append(token)
                row["us"].append(elapsed)
    return dict(rows=list(records.values()))


def call_pair(proc, engine, index, prompts):
    length = 1 if engine.first_token else 64
    jobs = [dict(id=str(index+i), model=engine.model.name, task="generate", trace=True,
                 input=dict(input_ids=ids, max_new_tokens=length))
            for i, (_, ids, _) in enumerate(prompts)]
    native = engine.engine == "native"
    data = json.dumps(jobs)+"\n"
    start = perf_counter_ns()
    proc.stdin.write(data)
    proc.stdin.flush()
    raw = [proc.stdout.readline() for _ in range(2 if native else 1)]
    wall = (perf_counter_ns()-start)/1000
    if native:
        replies = list(map(json.loads, raw))
        origin = min(r["request_accepted_us"] for r in replies)
        for row in replies:
            trace = row.pop("trace")
            if length==64 and [s["phase"] for s in trace[-63:]] != ["decode"]*63:
                raise ValueError("expected 63 decode steps")
            row.update(tokens=row.pop("ok")["token_ids"],
                       us=[s["finish_us"]-origin for s in trace[-length:]],
                       widths=[s["batch_width"] for s in trace],
                       accepted_us=row.pop("request_accepted_us")-origin)
    else:
        packet = json.loads(raw[0])
        replies = packet["rows"]
        version = packet["version"]
    by_id = {row["id"]: row for row in replies}
    rows = []
    for job, (key, ids, _) in zip(jobs, prompts, strict=True):
        row = by_id[job["id"]]
        times = row["us"]
        if (len(times) != length or len(row["tokens"]) != length or times != sorted(times)
                or not 0 < times[0] <= times[-1] <= wall or (length>1 and times[0]==times[-1])):
            raise ValueError("invalid generation timeline")
        row.update(id=key, inputs=len(ids))
        rows.append(row)
    pair = dict(rows=rows, wall_us=wall)
    if not native:
        pair["version"] = version
    return pair


def run_pairs(proc, args, prompts, result):
    if len(prompts)%2:
        raise ValueError("expected pairs")
    warm = call_pair(proc, args, 0, prompts[:2])
    if args.engine == "vllm":
        result["version"] = warm["version"]
    for trial in range(args.repeats):
        pairs = [call_pair(proc, args, 2+trial*len(prompts)+i, prompts[i:i+2])
                 for i in range(0,len(prompts),2)]
        if [r["tokens"] for r in pairs[0]["rows"]] != [r["tokens"] for r in warm["rows"]]:
            raise ValueError("warmup mismatch")
        result["trials"].append(pairs)
        if args.first_token:
            print(args.engine, trial, "first tokens", len(prompts), flush=True)
            continue
        first = sum(max(r["us"][0] for r in p["rows"]) for p in pairs)
        last = sum(max(r["us"][-1] for r in p["rows"]) for p in pairs)
        count = sum(r["inputs"] for p in pairs for r in p["rows"])
        print(args.engine, trial, "prompt tok/s", count*1e6/first,
              "decode tok/s", len(prompts)*63e6/(last-first), flush=True)
