"""Check the frozen Qwen3-4B BF16 cross-engine comparison before reporting rates."""
import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
from statistics import median

from check_channel_prefill import load
from check_half import score
from check_phases import measure
from dual import fixture
from phase_bench import file_digest_ids


def checkpoint(path, expected):
    """Bind the full-width, unquantized source to the exact archived checkpoint."""
    files = {}
    tensors = {}
    for p in sorted(path.iterdir()):
        if p.suffix not in (".json",".safetensors"):
            continue
        with p.open("rb") as stream:
            files[p.name] = file_digest(stream,"sha256").hexdigest()
            if files[p.name]!=expected.get(p.name):
                raise ValueError("unexpected file "+p.name)
            if p.suffix==".safetensors":
                stream.seek(0)
                header = json.loads(stream.read(int.from_bytes(stream.read(8),"little")))
                header.pop("__metadata__",None)
                if tensors.keys() & header.keys():
                    raise ValueError("duplicate tensor")
                tensors.update(header)
    cfg = json.loads((path/"config.json").read_text())
    fields = dict(architectures=["Qwen3ForCausalLM"], num_hidden_layers=36,
                  hidden_size=2560, intermediate_size=9728, num_attention_heads=32,
                  num_key_value_heads=8, head_dim=128, torch_dtype="bfloat16",
                  tie_word_embeddings=True)
    if (files!=expected or any(cfg[k]!=v for k,v in fields.items())
            or "quantization_config" in cfg or len(tensors)!=398
            or any(t["dtype"]!="BF16" for t in tensors.values())):
        raise ValueError("expected original Qwen3-4B BF16 weights")
    return dict(fields, tensors=len(tensors),
                layout_sha256=sha256(json.dumps({k:t["shape"] for k,t in tensors.items()},
                                                sort_keys=True).encode()).hexdigest())


def audit(data, external, ref, gpu, prompts):
    # The native profile is tied to the reviewed graph binary, not its CLI version.
    if (data["gpu"]!=gpu or len(gpu)!=1 or not gpu[0] or data["files"]!=ref["files"]
            or data["input_sha256"]!=file_digest_ids(prompts) or len(data["trials"])!=1
            or data["version"]!=ref["version"] or data["engine"]!=ref["engine"]):
        raise ValueError("GPU, model, inputs or engine mismatch")
    if external:
        r = data["runtime"]
        required = dict(dtype="torch.bfloat16",head_dtype="torch.bfloat16",kv_dtype="torch.bfloat16",
                        kv_bytes=288*2**20, prefix=False,speculative=False,quantization=None,
                        max_len=1024,sequences=2,tp=1,pp=1,dp=1,temperature=0,
                        ignore_eos=True,max_tokens=64)
        if (data["dtype"]!="bfloat16" or data["kv_mib"]!=288
                or any(k not in r or r[k]!=v or type(r[k])!=type(v) for k,v in required.items())
                or r["blocks"]*r["block_size"]!=2048):
            raise ValueError("vLLM precision, capacity or generation mismatch")
    elif (not ref["worker"] or data["worker"]!=ref["worker"] or "placement" in data):
        raise ValueError("unverified native worker or placement")
    return measure(data["trials"][0],ref["trials"][0],prompts)


def quality(root, runtime):
    prior = root.parent/"bf16-output"
    runs = [json.loads(load(prior,"graph")),json.loads(load(root,"panel"))]
    graph = json.loads(load(prior,"graph-phase"))
    if (runs[0]["worker"]!=graph["worker"] or any(r["files"]!=graph["files"] for r in runs)
            or runs[1]["version"]!=dict(vllm="0.35.0",kv_mib=288,runtime=dict(runtime,max_tokens=1))):
        raise ValueError("accuracy run does not match the timed configuration")
    scores = {}
    for i,name in enumerate(("plain","prefix","held-plain","held-prefix")):
        folder = root.parent/("half" if i>=2 else "channel")
        labels = json.loads(load(folder,"held-labels" if i>=2 else "labels"))
        panels = [([r]+r["extra"])[i] for r in runs]
        if len(labels["rows"])!=384 or any(p["panel"]!=labels[name.split("-")[-1]] for p in panels):
            raise ValueError("accuracy inputs changed")
        scores[name] = [score(labels,p["quality"],p["quality"])["correct"] for p in panels]
    return scores


def check(root, model=None, *, diagnostic=False):
    prompts = fixture("native")
    prior = root.parent/"bf16-output"
    native = json.loads(load(prior,"graph-phase"))
    external = json.loads(load(root.parent/"bf16-gate","external"))
    if native["files"]!=external["files"] or external["dtype"]!="bfloat16":
        raise ValueError("different reference weights or precision")
    if model and checkpoint(model,native["files"])!=json.loads((root/"checkpoint.json").read_text()):
        raise ValueError("layout changed")
    arms = ("external-a","native-a","native-b","external-b")
    folder = root/"default" if diagnostic else root
    runs = [json.loads(load(folder,k)) for k in arms]
    if runs[0]["runtime"]["block_size"]!=(64 if diagnostic else 16):
        raise ValueError("unexpected page width")
    if runs[0]["runtime"]!=runs[3]["runtime"]:
        raise ValueError("vLLM settings changed between runs")
    stats = {}
    for name,run in zip(arms,runs,strict=True):
        other = name.startswith("external")
        stats[name] = audit(run,other,external if other else native,runs[0]["gpu"],prompts)
    for engine in ("native","external"):
        stats[engine] = {k:median(stats[engine+"-"+i][k] for i in ("a","b"))
                         for k in stats["native-a"]}
    metrics = ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")
    stats["gains"] = {k:stats["native"][k]/stats["external"][k]-1 for k in metrics}
    if not diagnostic:
        stats["scores"] = quality(root,runs[0]["runtime"])
        stats["quality_pass"] = all(a>=b for a,b in stats["scores"].values())
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--model",type=Path,help="also inspect the local safetensors")
    parser.add_argument("--require-win",action="store_true")
    args = parser.parse_args()
    result = check(args.root,args.model)
    result["default_page_diagnostic"] = check(args.root, diagnostic=True)
    print(json.dumps(result,indent=2))
    if args.require_win and (not result["quality_pass"] or min(result["gains"].values())<=0):
        raise SystemExit("accuracy or throughput requirement failed")
