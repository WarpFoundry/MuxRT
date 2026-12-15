"""Replay the effect of successive RMS reductions on the generated answer."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from rms_oracle import ROOT
from rms_trees import replace, variant
from staggered_panel import identity, schedule, schedule_digest


def build(folder, binary):
    plugin = folder/"extensions/dense-cuda"
    shutil.copytree(ROOT/"extensions/dense-cuda", plugin)
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    header = plugin/"full_window.cuh"
    src = header.read_text()
    alt = variant(src, 16, 8, True)
    mark = "template<bool Round=false>"
    kernels = alt[src.index(mark):alt.index(mark)]
    src = replace(src, mark, kernels+'#include "rms_causal.cuh"\n'+mark)
    src = replace(src, "void run(const Layer& b, bool first", "void run(const Layer& b, unsigned layer, bool first")
    src = replace(src, "const bool fused=b.q.fp4.codes;", """const bool fused=b.q.fp4.codes;
        static unsigned limit=0;
        if (span && first) {
            std::ifstream file(std::getenv("MUXRT_SITE_LIMIT"));
            require(bool(file>>limit) && limit<=71 && !boundary,"invalid RMS site limit");
        }""")
    src = replace(src, "post_rms<true,true><<<n,256>>>(compact ? q : x,b.post,scratch,eps,out,b.gate.fp4.global);",
                  """if (span && 2*layer<limit) {
                grouped_post<true,true><<<n,512>>>(compact ? q : x,b.post,scratch,eps,out,b.gate.fp4.global);
                if (limit==71) causal::observe<true>(2*layer,n,compact ? q : x,b.post,scratch,eps,b.gate.fp4.global);
            } else post_rms<true,true><<<n,256>>>(compact ? q : x,b.post,scratch,eps,out,b.gate.fp4.global);""")
    src = replace(src, "else if (fused && next)", """else if (fused && next && span && 2*layer+1<limit) {
            striped_following<true,true><<<n,256>>>(x,next,scratch,eps,out,(&b+1)->q.fp4.global);
            if (limit==71) causal::observe<false>(2*layer+1,n,x,next,scratch,eps,(&b+1)->q.fp4.global);
        } else if (fused && next)""")
    header.write_text(src)
    decoder = plugin/"decoder.cuh"
    decoder.write_text(replace(decoder.read_text(), "full.run(b,", "full.run(b,&b-layers.data(),"))
    (folder/"src").symlink_to(ROOT/"src", target_is_directory=True)
    (folder/"bin").mkdir()
    shutil.copy2(binary, folder/"bin/muxrt")
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=folder, check=True)
    finally:
        (folder/"src").unlink()


def replay(binary, model, folder, collect, *, length=64):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = [tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
    target = folder/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    limit, log = folder/"limit", folder/"sites"
    limit.write_text("0")
    env = dict(os.environ, MUXRT_SITE_LIMIT=str(limit), MUXRT_SITE_LOG=str(log))
    result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest())
    with subprocess.Popen([binary, "run", target/"deploy.json"], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        key = 0

        def generate(ids, count):
            nonlocal key
            key += 1
            limit.write_text(str(count))
            request = dict(id=str(key), model=model.name, task="generate",
                           input=dict(input_ids=ids, max_new_tokens=length, stop_ids=stops))
            print(json.dumps(request), file=proc.stdin, flush=True)
            answer = json.loads(proc.stdout.readline())
            if answer["id"] != str(key) or "ok" not in answer:
                raise ValueError(answer)
            return answer["ok"]["token_ids"]

        collect(result, generate, log)
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
    return result


def run(binary, model, folder):
    def collect(result, generate, log):
        for holdout in (False, True):
            panel = schedule(model, True, holdout=holdout)
            rows = []
            for i, pair in enumerate(panel):
                for ids, _ in pair:
                    base = generate(ids, 0)
                    log.write_text("")
                    end = generate(ids, 71)
                    sites = [list(map(int, line.split())) for line in log.read_text().splitlines()]
                    if [r[0] for r in sites] != list(range(71)):
                        raise ValueError("expected one uninterrupted prefill")
                    # At a site without any code or scale change, the two
                    # prefixes feed identical data into the remaining layers.
                    steps = [[site, generate(ids, site+1) if site < 70 else end]
                             for site, _, codes, scales, _ in sites if codes or scales]
                    if (steps[-1][1] if steps else base) != end:
                        raise ValueError("unexplained answer")
                    rows.append(dict(base=base, end=end, sites=sites, steps=steps))
                print(holdout, i, key, flush=True)
            result["holdout" if holdout else "original"] = dict(panel=schedule_digest(panel), rows=rows)
    return replay(binary, model, folder, collect)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.model:
        with TemporaryDirectory() as folder:
            result = run(args.binary, args.model, Path(folder))
        args.output.write_text(json.dumps(result)+"\n")
    else:
        build(args.output.resolve(), args.binary)
