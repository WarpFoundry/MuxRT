"""Measure early down projection errors before and after sparse FP32 correction."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from rms_causal import replay
from rms_trees import replace
from staggered_panel import schedule, schedule_digest


def instrument(folder):
    plugin = folder/"extensions/dense-cuda"
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    header = plugin/"full_window.cuh"
    src = replace(header.read_text(), "class Plan {", """#ifdef MUXRT_DENSE_NVFP4
#include "down_recheck.cuh"
#endif
class Plan {""")
    src = replace(src, "const Layer& b, bool first", "const Layer& b, unsigned layer, bool first")
    src = replace(src, "const bool fused=b.q.fp4.codes;", """const bool fused=b.q.fp4.codes;
        static unsigned patch=0;
        if (span && first) {
            std::ifstream file(std::getenv("MUXRT_SITE_LIMIT"));
            require(bool(file>>patch) && patch<=1 && !boundary,"invalid down intervention");
        }""")
    src = replace(src, "fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));",
                  """auto codes=reinterpret_cast<unsigned char*>(scratch);
            if (n>=16)
                muxrt::cuda::nvfp4::pack<true,8><<<n*(inner/512),64>>>(
                    out,codes,codes+n*inner/2,n,inner/16,b.down.fp4.global);
            else muxrt::cuda::nvfp4::pack<true><<<(n*inner/4+127)/128,128>>>(
                    out,codes,codes+n*inner/2,n,inner/16,b.down.fp4.global);
            fp4.packed_product(b.down.fp4,out,h,inner,n,codes);
            if (span && layer<5) recheck::run(layer,n,fp4,b.down.fp4,scratch,out,patch);""")
    header.write_text(src)
    decoder = plugin/"decoder.cuh"
    decoder.write_text(replace(decoder.read_text(), "full.run(b,", "full.run(b,&b-layers.data(),"))


def run(binary, model, folder):
    def collect(result, generate, log):
        for holdout in (False, True):
            panel = schedule(model, True, holdout=holdout)
            rows = []
            for i, pair in enumerate(panel):
                for ids, _ in pair:
                    arms = []
                    for patch in (0, 1):
                        log.write_text("")
                        tokens = generate(ids, patch)
                        sites = []
                        for line in log.read_text().splitlines():
                            layer, alpha, *entries = map(int, line.split())
                            if layer != len(sites) or len(entries) % 5:
                                raise ValueError("malformed projection record")
                            sites.append([alpha, sorted(entries[j:j+5] for j in range(0, len(entries), 5))])
                        if len(sites) != 5:
                            raise ValueError("expected one uninterrupted prefill")
                        arms.append(dict(tokens=tokens, sites=sites))
                    rows.append(arms)
                print(holdout, i, flush=True)
            result["holdout" if holdout else "original"] = dict(panel=schedule_digest(panel), rows=rows)
    return replay(binary, model, folder, collect)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.binary, args.model, Path(folder))
    args.output.write_text(json.dumps(result, separators=(",", ":"))+"\n")
