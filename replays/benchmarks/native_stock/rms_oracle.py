"""Build an isolated RMS rounding probe and replay the NVFP4 lookup prompts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import length_panel
import warehouse
from staggered_panel import identity

ROOT = Path(__file__).resolve().parents[3]


def instrument(src, *, stable=False):
    kernels = src[src.index("// Reduce eight"):src.index("template<bool Round=false>")]
    refined = '#include "rms_refine.cuh"\n'
    refined += kernels.replace("post_rms", "refined_post_rms").replace(
        "grouped_rms", "refined_grouped_rms").replace(
        "rsqrtf(__fdividef(total,2560.f)+eps)", "refined_rms(total,eps)")
    refined = refined.replace("v[i]*scale*float(weights[i])", "weighted(v[i],float(weights[i]),scale)").replace(
        "vals[j][i]*scale*float(w[i])", "weighted(vals[j][i],float(w[i]),scale)")
    refined = refined.replace("float scale=refined_rms", "auto scale=refined_rms")
    if refined.count("refined_rms(total,eps)") != 2 or refined.count("weighted(") != 2:
        raise ValueError("unexpected scale calculation")
    if stable:
        refined = '#define MUXRT_AUDIT_STABLE\n#include "rms_refine.cuh"\n#include "rms_stable.cuh"\n'
    hooks = {
        "class Plan {": refined + '\n#include "rms_oracle.cuh"\nclass Plan {',
        "            project(b.q,norm,qd+2*kd,h);": """            if (!decode && b.q.fp4.codes)
                oracle::observe("input",first,x,b.input,norm,eps,b.q.fp4.global,n);
            project(b.q,norm,qd+2*kd,h);""",
        "            if (decode && b.pair_gate) {": """            if (!decode && b.gate.fp4.codes)
                oracle::observe("post",true,compact ? q : x,b.post,norm,eps,b.gate.fp4.global,n);
            if (decode && b.pair_gate) {""",
    }
    for key, replacement in hooks.items():
        if src.count(key) != 1:
            raise ValueError("worker changed, check audit hooks")
        src = src.replace(key, replacement)
    return src


def stable_trial(src):
    import re
    # The private worker is limited to the NVFP4 replay. Keep both
    # residual boundaries and the existing pack specialization.
    marker = "class Plan {"
    header, body = src.split(marker)
    for kernel, post, width in (("grouped_rms", "false", 512), ("post_rms", "true", 256)):
        def launch(match):
            flags = ","+match[1] if match[1] else ""
            return f"stable_rms<{post}{flags}><<<n,320>>>"
        body, count = re.subn(kernel + r"(?!<true,false,true>)(?:<([a-z,]+)>)?<<<n," + str(width) + ">>>", launch, body)
        if count != 4:
            raise ValueError(f"unexpected {kernel} calls")
    return header+'#include "rms_refine.cuh"\n#include "rms_stable.cuh"\n'+marker+body


def post_only(src):
    # Test in a private worker. Only the Add specialization of post_rms
    # consumes the correction. The embedding uses the original calculation.
    start = src.index("// The embedding and post-attention")
    end = src.index("template<bool Round=false>")
    post = src[start:end]
    old = "float scale=rsqrtf(__fdividef(total,2560.f)+eps);"
    value = "B(vals[j][i]*scale*float(w[i]))"
    if post.count(old) != 1 or post.count(value) != 1:
        raise ValueError("post_rms changed")
    post = post.replace(old, "auto scale=refined_rms(total,eps); float base=rsqrtf(__fdividef(total,2560.f)+eps);")
    post = post.replace(value, "B(Add ? weighted(vals[j][i],float(w[i]),scale) : vals[j][i]*base*float(w[i]))")
    return src[:start] + '#include "rms_refine.cuh"\n' + post + src[end:]


def separate_prefill(src):
    # The RMS probes observe intermediate BF16 values before FP4 packing.
    old = "const bool fused=decode && b.q.fp4.codes;"
    src = src.replace("const bool fused=b.q.fp4.codes;", old)
    if src.count(old) != 1:
        raise ValueError("check NVFP4 prefill probe routing")
    return src


def build(tmp, binary, transform=instrument):
    plugin = tmp/"extensions/dense-cuda"
    shutil.copytree(ROOT/"extensions/dense-cuda", plugin)
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    shutil.copy(Path(__file__).with_name("rms_refine.cuh"), plugin)
    shutil.copy(Path(__file__).with_name("rms_stable.cuh"), plugin)
    header = plugin/"full_window.cuh"
    header.write_text(transform(separate_prefill(header.read_text())))
    (tmp/"src").symlink_to(ROOT/"src", target_is_directory=True)
    (tmp/"bin").mkdir()
    worker = tmp/"bin/muxrt"
    shutil.copy2(binary, worker)
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=tmp, check=True)
    finally:
        (tmp/"src").unlink()
    return worker


def prompts(model):
    panel = warehouse.prepare(model)
    for row in panel["rows"]:
        yield "lookup", row
    for row in length_panel.prepare(panel["tokenizer"])["rows"]:
        if len(row["tokens"]) >= 17:
            yield "length", row


def run(tmp, binary, model):
    target = tmp/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    config = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
    plan, = config["plans"]
    live = target/"live.json"
    live.write_text(json.dumps(config))
    audit = tmp/"rms.jsonl"
    result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                  layout=plan["options"]["muxrt_resident_layout"], trials=[])
    with subprocess.Popen([binary, "run", live], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, MUXRT_RMS_AUDIT=str(audit)), text=True) as proc:
        for group, item in prompts(model):
            job = dict(id=str(len(result["trials"])), model=model.name, task="generate",
                       input=dict(input_ids=item["tokens"], max_new_tokens=1))
            print(json.dumps(job), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            token, = response["ok"]["token_ids"]
            records = [json.loads(line) for line in audit.read_text().splitlines()]
            audit.unlink()
            if [r["site"] for r in records] != ["input", "post"]*36:
                raise ValueError("incomplete layer trace")
            result["trials"].append(dict(group=group, id=item["id"], token=token,
                                         prompt=sha256(json.dumps(item["tokens"]).encode()).hexdigest(),
                                         records=records))
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("audit service failed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "binary", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stable", action="store_true", help="audit compensated FP32 summation")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stable-worker", action="store_true", help="build a private stabilized worker")
    modes.add_argument("--post-only", action="store_true",
                        help="write a private experimental NVFP4 worker directory instead of an audit file")
    args = parser.parse_args()
    if args.stable and (args.stable_worker or args.post_only):
        parser.error("choose an audit or a trial worker")
    if args.post_only or args.stable_worker:
        args.output.mkdir()
        print(build(args.output.resolve(), args.binary, stable_trial if args.stable_worker else post_only))
        raise SystemExit(0)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        report = run(tmp, build(tmp, args.binary, lambda src: instrument(src, stable=args.stable)), args.model)
    args.output.write_text(json.dumps(report)+"\n")
