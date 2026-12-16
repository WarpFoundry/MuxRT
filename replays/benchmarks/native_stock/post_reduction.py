"""Build isolated 2560-channel post-attention variants and audit their free answers."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

from tokenizers import Tokenizer

from check_client_burst import measure_stream, read, verify
from check_four import ROOT
from check_staggered import score
from readout_margin import build
from rms_trees import replace
from staggered_panel import four_panel, identity, quality_rows, schedule_digest
from vllm_runtime import bf16_kv_bytes


def variant(src, name):
    grouped = "grouped_rms<true,false,true><<<n,512>>>(compact ? q : x,b.post,norm,eps,out);"
    if name == "striped":
        return replace(src, "if (grouped_post_norm) "+grouped+"\n            else post_rms<true>", "post_rms<true>")
    if name == "compensated":
        src = replace(src, "class Plan {", '#include "rms_refine.cuh"\n#include "rms_stable.cuh"\nclass Plan {')
        return replace(src, grouped, grouped.replace("grouped_rms<true,false,true><<<n,512>>>",
                                                     "stable_rms<true,true><<<n,320>>>"))
    raise ValueError(name)


def prepare(binary, folder, name):
    folder.mkdir()

    def transform(src):
        if name == "compensated":
            for header in ("rms_refine.cuh", "rms_stable.cuh"):
                shutil.copy(Path(__file__).with_name(header), folder/"extensions/dense-cuda")
        return variant(src, name)

    build(folder, binary, name="full_window.cuh", transform=transform)


def audit(folder, model):
    config = json.loads((model/"config.json").read_text())
    kv = bf16_kv_bytes(config, 4)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    machine = identity(model)
    workers = {}
    retained = {"striped": True, "compensated": True}
    for seed, reference in ((408024, ROOT/"refresh/shared-client"),
                            (51798421, ROOT.parent/"bf16-matrix/answer-context")):
        panel = four_panel(model, seed)
        tasks = quality_rows(model, quality_seed=seed)
        expected = dict(machine, schedule=schedule_digest(panel), seed=seed)

        def correct(data, engine):
            verify(data, expected, engine, "bf16", kv)
            if engine == "muxrt" and data["layout"] != "projection-cache-36":
                raise ValueError("wrong layout")
            output = measure_stream(panel, data["trials"])[2]
            grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
            return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

        required = set()
        baseline = set()
        for engine in ("muxrt", "vllm"):
            for tag in ("bf16", "bf16-reverse"):
                answers = correct(read(reference, tag+"-"+engine), engine)
                required.update(answers)
                if engine == "vllm":
                    baseline.update(answers)
        for name in ("striped", "compensated"):
            run = read(folder, f"{name}-{seed}")
            if workers.setdefault(name, run["worker"]) != run["worker"]:
                raise ValueError("candidate changed across panels")
            successes = correct(run, "muxrt")
            retained[name] &= required <= successes
            print(seed, name, len(successes), "missing vLLM", sorted(baseline-successes),
                  "missing union", sorted(required-successes),
                  "additional", sorted(successes-required))
    if len(set(workers.values())) != len(workers):
        raise ValueError("identical candidate workers")
    return retained


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="model for audit or source CLI for build")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", choices=("striped", "compensated"))
    args = parser.parse_args()
    if args.build:
        prepare(args.path, args.folder.resolve(), args.build)
    else:
        raise SystemExit(0 if any(audit(args.folder, args.path).values()) else 1)
