"""Inspect first-token score gaps before and after BF16 vocabulary rounding."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from staggered_panel import identity, schedule, schedule_digest

ROOT = Path(__file__).resolve().parents[3]
MARK = "                if (!readback && pick) check(cudaMemcpy(picks,winner,outputs*sizeof(Choice),cudaMemcpyDeviceToHost));"
PROBE = """
                if (outputs && !replay) {
                    require(rows.size()==outputs && pick,"complete greedy prefill only");
                    const size_t count=size_t(outputs)*s.vocab, bytes=count*sizeof(float);
                    std::vector<float> observed(2*count);
                    check(cudaMemcpy(observed.data(),scores,bytes,cudaMemcpyDeviceToHost));
                    // The greedy winner has already been recorded. Reuse the
                    // score buffer for unrounded products on the same inputs.
                    auto project=[&](auto compact) {
                        constexpr bool mode=decltype(compact)::value;
                        for (unsigned i=0;i<outputs;++i)
                            readout::logits<false,1,mode><<<(s.vocab+3)/4,dim3(32,4)>>>(
                                head,readout_masks,normalized+i*s.hidden,scores+i*s.vocab,s.hidden,s.vocab);
                    };
                    if (s.compact_bytes) project(std::true_type{});
                    else project(std::false_type{});
                    check(cudaMemcpy(observed.data()+count,scores,bytes,cudaMemcpyDeviceToHost));
                    std::ofstream file(std::getenv("MUXRT_SCORE_FILE"),std::ios::binary);
                    file.write(reinterpret_cast<const char*>(observed.data()),2*bytes);
                    require(bool(file),"score write failed");
                }
"""


def build(folder, binary, probe=PROBE, name="decoder.cuh", mark=MARK, transform=None):
    plugin = folder/"extensions/dense-cuda"
    shutil.copytree(ROOT/"extensions/dense-cuda", plugin)
    header = plugin/name
    src = header.read_text()
    if not transform and src.count(mark) != 1:
        raise ValueError("unexpected readout")
    header.write_text(transform(src) if transform else src.replace(mark, probe+mark))
    (folder/"src").symlink_to(ROOT/"src", target_is_directory=True)
    (folder/"bin").mkdir()
    shutil.copy2(binary, folder/"bin/muxrt")
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=folder, check=True)
    finally:
        (folder/"src").unlink()


def summarize(raw, winner, targets):
    rounded, scores = np.fromfile(raw, dtype=np.float32).reshape(2, -1)
    return summarize_scores(rounded, scores, winner, targets)


def summarize_scores(rounded, scores, winner, targets):
    bits = scores.view(np.uint32)
    expected = (bits+0x7fff+((bits >> 16) & 1)) & np.uint32(0xffff0000)
    if (not np.isfinite(scores).all() or not np.array_equal(expected, rounded.view(np.uint32))
            or rounded.argmax() != winner):
        raise ValueError("score rounding or greedy pick changed during replay")
    best = int(scores.argmax())
    ids = sorted({winner, best, *targets})
    return dict(winner=winner, best=best, ties=int((rounded == rounded[winner]).sum()),
                scores=[[i, float(scores[i]), float(rounded[i]), int((scores > scores[i]).sum())+1]
                        for i in ids])


def run(model, binary, tmp):
    from check_decode_width import PREVIOUS
    from check_rms_holdout import DATA
    from check_staggered import audit

    target = tmp/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    raw = tmp/"scores.bin"
    result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest())
    env = dict(os.environ, MUXRT_SCORE_FILE=str(raw))
    with subprocess.Popen([binary, "run", target/"deploy.json"], text=True, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for holdout in (False, True):
            panel = schedule(model, True, holdout=holdout)
            base = PREVIOUS.parent.parent
            controls = (DATA/"original", DATA/"fresh") if holdout else (base, base/"nvfp4-reductions")
            refs = [audit("nvfp4", "quality-vllm"+suffix, panel, controls=folder)[1]
                    for folder in controls for suffix in ("-0", "", "-320")]
            rows = []
            for i, pair in enumerate(panel):
                for j, (ids, _) in enumerate(pair):
                    targets = {r[i][j][0] for r in refs}
                    request = dict(id=str(len(rows)), model=model.name, task="generate",
                                   input=dict(input_ids=ids, max_new_tokens=1))
                    print(json.dumps(request), file=proc.stdin, flush=True)
                    token, = json.loads(proc.stdout.readline())["ok"]["token_ids"]
                    rows.append(summarize(raw, token, targets))
                    raw.unlink()
            result["holdout" if holdout else "original"] = dict(panel=schedule_digest(panel), rows=rows)
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, help="run a previously built probe on this NVFP4 checkpoint")
    args = parser.parse_args()
    if args.model:
        with TemporaryDirectory() as folder:
            args.output.write_text(json.dumps(run(args.model, args.binary, Path(folder)))+"\n")
    else:
        args.output.mkdir()
        build(args.output, args.binary)
