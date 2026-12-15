"""Observe post-rotary BF16 queries before the first three span launches."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build

MARK = "        if (probe) check(cudaMemsetAsync(changed,0,sizeof(unsigned)));"
PROBE = """
        if (span && n>4) {
            static unsigned index=0;
            if (first) index=0;
            if (index++<3) {
                std::vector<B> observed(n*qd);
                check(cudaMemcpy(observed.data(),span_queries,n*qd*sizeof(B),cudaMemcpyDeviceToHost));
                std::ofstream file(std::getenv("MUXRT_QUERY_FILE"),std::ios::binary|std::ios::app);
                file.write(reinterpret_cast<const char*>(observed.data()),n*qd*sizeof(B));
                require(bool(file),"query dump failed");
            }
        }
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, PROBE, "full_window.cuh", MARK)
