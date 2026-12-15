"""Replay prefixes of tiled down projections in single-request NVFP4 prefill."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from rms_causal import replay
from rms_trees import replace
from staggered_panel import schedule, schedule_digest


def instrument(folder, isolate):
    plugin = folder/"extensions/dense-cuda"
    for name in ("rms_causal.cuh", "down_flow.cuh"):
        shutil.copy(Path(__file__).with_name(name), plugin)
    header = plugin/"full_window.cuh"
    src = replace(header.read_text(), "template<bool Round=false>", """#ifdef MUXRT_DENSE_NVFP4
#include "rms_causal.cuh"
#include "down_flow.cuh"
#endif
template<bool Round=false>""")
    src = replace(src, "void run(const Layer& b, bool first", "void run(const Layer& b, unsigned layer, bool first")
    src = replace(src, "const bool fused=b.q.fp4.codes;", """const bool fused=b.q.fp4.codes;
        static unsigned limit=0;
        if (span && first) {
            std::ifstream file(std::getenv("MUXRT_SITE_LIMIT"));
            require(bool(file>>limit) && limit<=36 && !boundary,"invalid down limit");
        }""")
    original = "fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));"
    src = replace(src, original, """if (span && layer>=limit) {
                auto codes=reinterpret_cast<unsigned char*>(scratch);
                auto scales=codes+n*inner/2;
                muxrt::cuda::nvfp4::pack<true,8><<<n*(inner/512),64>>>(
                    out,codes,scales,n,inner/16,b.down.fp4.global);
                fp4.packed_product(b.down.fp4,out,h,inner,n,codes);
            } else {
                """+original+"""
                if (span && limit==36)
                    flow::observe(layer,n,compact ? q : x,out,next,eps,next ? (&b+1)->q.fp4.global : 0,
                                  fp4,b.down.fp4,scratch);
            }""")
    if isolate:
        src = replace(src, "static unsigned limit=0;", "static unsigned limit=0,route=0;")
        src = replace(src, 'require(bool(file>>limit) && limit<=36 && !boundary,"invalid down limit");',
                      """require(bool(file>>limit>>route) && limit>0 && limit<36 && route<2 && !boundary,
                    "invalid down intervention");""")
        src = replace(src, "        if (probe) {\n            unsigned mismatch;", """        if (span && layer+1==limit) {
            // Both arms have the same incoming residual. Consume one down
            // result in RMSNorm and the other along the skip connection.
            float* copy;
            check(cudaMalloc(&copy,n*h*(sizeof(float)+sizeof(B))));
            auto base=reinterpret_cast<B*>(copy+n*h);
            check(cudaMemcpyAsync(copy,x,n*h*sizeof(float),cudaMemcpyDeviceToDevice));
            fp4.packed_product(b.down.fp4,base,h,inner,n,reinterpret_cast<unsigned char*>(scratch));
            grouped_rms<true,true><<<n,512>>>(copy,next,scratch,eps,route ? base : out,(&b+1)->q.fp4.global);
            combine<<<n*h/256,256>>>(route ? out : base,x,n*h);
            check(cudaFree(copy));
            return;
        }
        if (probe) {
            unsigned mismatch;""")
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
                    log.write_text("")
                    tokens = [generate(ids, limit)[0] for limit in range(37)]
                    sites = [list(map(int, line.split())) for line in log.read_text().splitlines()]
                    if [r[0] for r in sites] != list(range(36)):
                        raise ValueError("expected all down projections")
                    rows.append(dict(tokens=tokens, sites=sites))
                print(holdout, i, flush=True)
            result["holdout" if holdout else "original"] = dict(panel=schedule_digest(panel), rows=rows)
    return replay(binary, model, folder, collect, length=1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.binary, args.model, Path(folder))
    args.output.write_text(json.dumps(result)+"\n")
