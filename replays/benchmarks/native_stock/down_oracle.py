"""Sample the terminal prefill down projection without changing model outputs."""
from pathlib import Path
import json
import os
import subprocess
import sys

import four_split
from readout_margin import build
from rms_trees import replace


def instrument(folder, source):
    source = four_split.instrument(folder, source)
    plugin = folder/"extensions/dense-cuda"
    path = plugin/"four_split.cuh"
    code = path.read_text()
    aux = Path(__file__).with_suffix(".cuh").read_text()
    before, observe = aux.split("inline void observe")
    code = replace(code, "inline void start()", before+"inline void start()")
    code = replace(code, "(H+Max)*(K/parts)*9/16+parts*Max*H*sizeof(float)", "96u<<20")
    code = replace(code, "merge<<<n*H/256,256>>>(sums,out,n*H,parts,w.alpha);",
                   "for(unsigned j=1;j<=parts;++j) save(sums+(j*n-1)*H,H*sizeof(float));")
    path.write_text(code.rstrip()[:-1]+"inline void observe"+observe+"}\n")
    header = plugin/"full_window.cuh"
    code = replace(header.read_text(), "fp4.product<true>(",
                   "if (span) segment::before(out,n);\n            fp4.product<true>(")
    header.write_text(replace(code, "segment::project(", "segment::observe("))
    return source


def compile_worker(binary, folder):
    folder.mkdir()
    build(folder, binary, name="worker.cu", transform=lambda s: instrument(folder, s))


def capture(model, folder, split):
    from check_four import ROOT, read, SEED
    from staggered_panel import quality_rows

    binary = folder/"bin/muxrt"
    target = folder/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    raw = folder/"samples.bin"
    raw.unlink(missing_ok=True)
    env = dict(os.environ, MUXRT_ORACLE_FILE=str(raw.resolve()), MUXRT_SPLIT_DOWN="1")
    rows = []
    with subprocess.Popen([binary, "run", target/"deploy.json"], text=True, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for seed in (SEED, 2082451485):
            ref = (read(ROOT/"readout", "new-a") if seed == SEED else
                   json.loads((split/f"{seed}-release.json").read_text()))
            lookup = quality_rows(model, quality_seed=seed)[1]
            for i in (15, 25, 29, 31):
                ids = lookup[i]["tokens"]
                request = dict(id=str(len(rows)), model=model.name, task="generate",
                               input=dict(input_ids=ids, max_new_tokens=1))
                print(json.dumps(request), file=proc.stdin, flush=True)
                token, = json.loads(proc.stdout.readline())["ok"]["token_ids"]
                expected = ref["trials"][i//2]["rows"][2*(i%2)+1]["tokens"][0]
                if token != expected:
                    raise ValueError((seed, i, token, expected))
                rows.append(dict(seed=seed, index=i, length=len(ids), token=token))
                print(rows[-1], raw.stat().st_size, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("worker failed")
    (folder/"rows.json").write_text(json.dumps(rows)+"\n")


if __name__ == "__main__":
    binary, folder, model, split = map(Path, sys.argv[1:])
    compile_worker(binary, folder)
    capture(model, folder, split)
