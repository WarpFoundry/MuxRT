"""Capture first-block projection boundaries in the short BF16 serial cases."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build

MARK = "        auto out=reinterpret_cast<B*>(up);"
PROBE = """
        static unsigned layer=0;
        if (first) layer=0;
        const unsigned index=layer++;
        auto save=[&](unsigned i,const B* data,unsigned dim,bool output) {
            if(n<=4 || n>32 || index*4+i>4) return;
            std::vector<B> values(n*dim);
            check(cudaMemcpy(values.data(),data,n*dim*sizeof(B),cudaMemcpyDeviceToHost));
            std::string name=std::string(std::getenv("MUXRT_PRODUCT_DIR"))+"/native-"+
                std::to_string(n)+"-"+std::to_string(index*4+i)+(output?"-out":"-in");
            std::ofstream file(name,std::ios::binary|std::ios::app);
            file.write(reinterpret_cast<const char*>(values.data()),n*dim*sizeof(B));
            require(bool(file),"projection dump failed");
        };
"""


def instrument(src):
    markers = [
        ("project(b.q,norm,qd+2*kd,h);", "norm", "h", "qd+2*kd"),
        ("project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);", "reinterpret_cast<B*>(attention)", "qd", "h"),
        ("} else project(b.gate,norm,2*inner,h,probe);", "norm", "h", "2*inner"),
        ("project(b.down,middle,h,inner,probe);", "middle", "inner", "h"),
    ]
    if src.count(MARK) != 1:
        raise ValueError("unexpected stage")
    src = src.replace(MARK, MARK+PROBE)
    for i, (mark, data, cols, rows) in enumerate(markers):
        if src.count(mark) != 1:
            raise ValueError("unexpected projection")
        src = src.replace(mark, mark+f"\n            save({i},{data},{cols},false);save({i},out,{rows},true);")
    return src


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=instrument)
