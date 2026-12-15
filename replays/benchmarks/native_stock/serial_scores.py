"""Capture the exact BF16 readout inputs and scores on single-request turns."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build

PROBE = """
                if (outputs) {
                    require(rows.size()==1 && outputs==1 && pick,"single greedy probe only");
                    std::vector<float> observed(2*s.hidden+s.vocab);
                    check(cudaMemcpy(observed.data(),x+(n-1)*s.hidden,s.hidden*sizeof(float),cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(observed.data()+s.hidden,normalized,s.hidden*sizeof(float),cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(observed.data()+2*s.hidden,scores,s.vocab*sizeof(float),cudaMemcpyDeviceToHost));
                    std::ofstream file(std::getenv("MUXRT_SCORE_FILE"),std::ios::binary|std::ios::app);
                    file.write(reinterpret_cast<const char*>(observed.data()),observed.size()*sizeof(float));
                    require(bool(file),"score write failed");
                }
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, PROBE)
