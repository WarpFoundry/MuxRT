"""Measure concurrent solo GEMV and prompt GEMM on disjoint activation rows."""
from argparse import ArgumentParser
from pathlib import Path

from peer_attention import attention
from readout_margin import build
from rms_trees import replace


def overlap(src):
    src = attention(src)
    src = replace(src, "class Plan {", """
__global__ void solo_down(const B* w,const B* x,B* y) {
    const unsigned lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
    w+=row*9728;
    float sum=0;
    #pragma unroll 16
    for(unsigned i=lane;i<9728;i+=32)
        sum=__fmaf_rn(float(__ldcs(w+i)),float(x[i]),sum);
    #pragma unroll
    for(int step=16;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
    if(!lane) y[row]=B(sum);
}

class Plan {
    cudaStream_t side=nullptr;
    cudaEvent_t ready=nullptr,done=nullptr;
public:
    ~Plan() {
        if (done) cudaEventDestroy(done);
        if (ready) cudaEventDestroy(ready);
        if (side) cudaStreamDestroy(side);
    }
private:""")
    src = replace(src, "        dual_decode=full_bf16 && cached_all;", """        dual_decode=full_bf16 && cached_all;
        if (dual_decode) {
            check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        }""")
    src = replace(src, "        namespace paired=", """        const bool concurrent=dual_decode && boundary && total>2 && total<=257 &&
                              (boundary==1 || boundary+1==total);
        namespace paired=""")
    src = replace(src, "            if (dual) {\n                if (columns==h)", """            if (concurrent) {
                const unsigned row=boundary==1 ? 0 : n-1;
                const unsigned offset=boundary==1 ? 1 : 0;
                auto a=input+row*columns;
                auto y=out+row*rows;
                check(cudaEventRecord(ready,cudaStreamPerThread));
                check(cudaStreamWaitEvent(side,ready,0));
                gemm.product(weight.bf16,input+offset*columns,out+offset*rows,rows,columns,n-1);
                if (columns==inner)
                    solo_down<<<h/4,128,0,side>>>(weight.bf16,a,y);
                else if (rows==2*inner)
                    muxrt::cuda::bf16_pair::vector_product<h,2*inner><<<2*inner/64,128,0,side>>>(
                        b.pair_gate,weight.bf16,a,y);
                else if (columns==h)
                    muxrt::cuda::bf16_vector_product<h><<<rows/2,32,0,side>>>(weight.bf16,a,y);
                else
                    muxrt::cuda::bf16_vector_product<qd><<<rows/2,32,0,side>>>(weight.bf16,a,y);
                check(cudaEventRecord(done,side));
                check(cudaStreamWaitEvent(cudaStreamPerThread,done,0));
                return;
            }
            if (dual) {
                if (columns==h)""")
    return replace(src, "else if (b.pair_gate && !compact", "else if (!concurrent && b.pair_gate && !compact")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=overlap)
