"""Check cached NVFP4 products against cuBLASLt on the same live packed inputs."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path

from readout_margin import build
from staggered_panel import identity
from tail_replay import run, short_prompts

MARK = "                launch<<<rows/32,64>>>(w.tiles,codes,codes+n*h/8,w.fp4.alpha,out,rows,n);"
COMPARE = """
                if (span) {
                    std::vector<B> actual(rows*n), reference(rows*n);
                    const size_t bytes=rows*n*sizeof(B);
                    check(cudaMemcpy(actual.data(),out,bytes,cudaMemcpyDeviceToHost));
                    fp4.packed_product(w.fp4,out,rows,h,n,reinterpret_cast<unsigned char*>(scratch));
                    check(cudaMemcpy(reference.data(),out,bytes,cudaMemcpyDeviceToHost));
                    require(!memcmp(actual.data(),reference.data(),bytes),"different NVFP4 span projection");
                    std::ofstream file(std::getenv("MUXRT_PROJECTION_LOG"),std::ios::app);
                    file<<n<<" "<<rows<<"\\n";
                    require(bool(file),"projection log failed");
                }
"""


def instrument(source):
    if source.count(MARK) != 1:
        raise ValueError("unexpected tiled projection")
    return source.replace(MARK, MARK+COMPARE)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if not args.model:
        args.folder.mkdir()
        build(args.folder, args.binary, name="full_window.cuh", transform=instrument)
    else:
        path = args.folder/"projection.log"
        path.touch(exist_ok=False)
        os.environ["MUXRT_PROJECTION_LOG"] = str(path.resolve())
        results = identity(args.model)
        results["control"] = run(args.model, args.binary, short_prompts)
        results["products"] = [list(map(int, line.split())) for line in path.read_text().splitlines()]
        (args.folder/"live.json").write_text(json.dumps(results)+"\n")
