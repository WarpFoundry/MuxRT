"""Dump the normalized output and each newly appended BF16 K/V row."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build

PROBE = """
                if (outputs) {
                    require(rows.size()==1 && outputs==1 && pick && layers.size()==36,"serial cache probe only");
                    std::ofstream file(std::getenv("MUXRT_CACHE_FILE"),std::ios::binary|std::ios::app);
                    std::vector<float> hidden(s.hidden);
                    check(cudaMemcpy(hidden.data(),normalized,s.hidden*sizeof(float),cudaMemcpyDeviceToHost));
                    file.write(reinterpret_cast<const char*>(hidden.data()),s.hidden*sizeof(float));
                    constexpr unsigned width=1024;
                    std::vector<uint16_t> observed(2*layers.size()*n*width);
                    auto cursor=observed.data();
                    for(const auto& b:layers) for(auto cache:{b.keys,b.values}) {
                        for(unsigned j=0;j<n;) {
                            const auto p=pos[j];
                            const unsigned slot=16*ids.at(p.table+p.index/16)+p.index%16;
                            const unsigned count=std::min(n-j,16u-p.index%16);
                            check(cudaMemcpy(cursor,static_cast<uint16_t*>(cache)+slot*width,
                                             count*width*sizeof(uint16_t),cudaMemcpyDeviceToHost));
                            cursor+=count*width;
                            j+=count;
                        }
                    }
                    file.write(reinterpret_cast<const char*>(observed.data()),observed.size()*sizeof(uint16_t));
                    require(bool(file),"cache dump failed");
                }
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, PROBE)
