"""Audit two simultaneous generations against the same vLLM panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from check_grouped_phases import check as check_groups, fixture, measure, read
from phase_bench import file_digest_ids
from sequence_panel import prepare

WORKER = "f5aa9876584b5035d54a6dd34436aed16e0d728c7e9346812e9b653865b650c8"


def verify_run(run, anchor, length):
    for field in ("engine", "version", "files", "gpu", "concurrency"):
        if run[field] != anchor[field]:
            raise ValueError(f"{field} changed")
    if run["engine"] == "native":
        if run["worker"] != WORKER:
            raise ValueError("worker changed")
    elif (run["runtime"] != dict(anchor["runtime"], max_tokens=length)
          or run["multiprocessing"] is not False):
        raise ValueError("external settings changed")


def responses(run, prompts, digest, length):
    if (run["panel"] != digest or run["input_sha256"] != file_digest_ids(prompts)
            or run["output_length"] != length or len(run["trials"]) != 1):
        raise ValueError("unexpected panel")
    rows = []
    for pair in run["trials"][0]:
        if len(pair["rows"]) != 2:
            raise ValueError("incomplete pair")
        for r in pair["rows"]:
            if len(rows) >= len(prompts):
                raise ValueError("unexpected extra response")
            key, ids, _ = prompts[len(rows)]
            if (r["id"] != key or r["inputs"] != len(ids) or r["widths"] != [2]*length
                    or len(r["tokens"]) != length or len(r["us"]) != length
                    or any(type(t) != int or not 0 <= t < 151936 for t in r["tokens"])):
                raise ValueError(f"invalid paired response for {key}")
            rows.append(r["tokens"])
    if len(rows) != len(prompts):
        raise ValueError("missing responses")
    return rows


def check(root, model, choices):
    repo = Path(__file__).resolve().parents[3]
    anchors = repo/"replays/evidence/agent-mix/grouped-phases"
    profile = repo/"extensions/dense-cuda/qk-norm/plugin.json"
    references = check_groups(anchors)
    labels = read(anchors.parent/"channel", "labels")
    plain = choices.read_bytes()
    if (sha256(plain).hexdigest() != labels["plain"]
            or sha256((model/"tokenizer.json").read_bytes()).hexdigest() != labels["tokenizer"]):
        raise ValueError("expected frozen choice panel and tokenizer")
    tasks = prepare(model,profile)
    digest = sha256((json.dumps(tasks)+"\n").encode()).hexdigest()
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(s) for s in json.loads(profile.read_text())["stops"]}
    if None in stops:
        raise ValueError("missing stop token")

    def correct(ids, item):
        if len(ids)==1:
            return ids[0] == labels["letters"][item["answer"]]
        end = next((i for i,t in enumerate(ids) if t in stops), len(ids))
        text = tokenizer.decode(ids[:end],skip_special_tokens=False)
        return text.strip().replace(", ",",") == item["answer"]

    result = {}
    for mode in ("bf16","nvfp4"):
        base = {name:read(anchors,mode+"-"+name+"-group") for name in ("native","vllm")}
        timing = read(root,mode+"-native-group")
        verify_run(timing,base["native"],64)
        if len(timing["trials"]) != 3 or timing["input_sha256"] != file_digest_ids(fixture("native")):
            raise ValueError("timing workload changed")
        trials = [measure(t,fixture("native"),base["vllm"]["trials"][0],"native",timing["version"])
                  for t in timing["trials"]]
        summary = result[mode] = dict(rates={k:median(t[k] for t in trials) for k in trials[0]})
        ref = references[mode]["vllm"]
        summary["archived_vllm"] = ref
        summary["change_pct"] = {k: 100*(summary["rates"][k]/ref[k]-1) for k in ref}
        for name, panel, hash_value, length in (("sequence", tasks, digest, 64),
                                                ("choices", json.loads(plain), labels["plain"], 1)):
            prompts = [(item["id"], item["tokens"], None) for item in panel["rows"]]
            output = {}
            for engine in base:
                run = read(root, f"{mode}-{engine}-{name}")
                verify_run(run,base[engine],length)
                output[engine] = responses(run,prompts,hash_value,length)
            scores = {e:sum(correct(t,item) for t,item in zip(rows,panel["rows"],strict=True))
                      for e,rows in output.items()}
            changed = sum(x!=y for x,y in zip(output["native"],output["vllm"],strict=True))
            summary[name] = dict(total=len(prompts), changed=changed, correct=scores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","model","choices"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    stats = check(args.root, args.model, args.choices)
    print(json.dumps(stats,indent=2))
    if any(mode[k]["changed"] for mode in stats.values() for k in ("sequence","choices")):
        raise SystemExit("paired continuations differ")
    if args.require_gains and any(mode["change_pct"][k] <= 0 for mode in stats.values()
                                 for k in ("prefill", "decode")):
        raise SystemExit("expected gains at both stages and precisions")
