// Compare decode and short span widths with non-split cuBLASLt on SM120.
#include <muxrt/nvfp4_decode.cuh>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fp=muxrt::cuda::nvfp4;
using B=__nv_bfloat16;

void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> T* allocate(size_t count) {
    T* p;
    check(cudaMalloc(&p,count*sizeof(T)));
    return p;
}

// Cover both signs, subnormals, zeros and different scales within every tile.
__global__ void fill(unsigned char* codes,unsigned char* scales,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned hash=(i^seed)*2654435761u;
    codes[i]=(hash>>24)^(hash>>11);
    if(i%8==0) scales[i/8]=i%152 ? 16+(hash>>16)%64 : 0;
}

template<unsigned k=2560,unsigned stripe=1>
void verify(fp::Gemm& gemm,unsigned rows) {
    auto codes=allocate<unsigned char>(rows*k/2);
    auto scales=allocate<unsigned char>(rows*k/16);
    auto cache=allocate<unsigned>(fp::decode::bytes(rows,k)/4);
    auto input=allocate<unsigned char>(4*k+128*k/16);
    auto output=allocate<B>(rows*8+1),ref=allocate<B>(rows*8+1);
    for(unsigned n=1;n<=8;++n) for(unsigned seed:{1,7,83,1019}) {
        fp::Weight w{codes,scales,1.f,0.00731f*seed};
        fill<<<rows*k/512,256>>>(codes,scales,seed);
        fill<<<n*k/512,256>>>(input,input+n*k/2,seed+31);
        // Initialize all scale tiles used by the active input rows.
        check(cudaMemset(input+n*k/2,0,128*k/16));
        std::vector<unsigned char> table(128*k/16);
        for(unsigned row=0;row<n;++row) for(unsigned j=0;j<k/16;++j)
            table[fp::scale_slot(row,j,k/16)]=(j+row*53+seed)%80;
        check(cudaMemcpy(input+n*k/2,table.data(),table.size(),cudaMemcpyHostToDevice));
        fp::decode::arrange<k,stripe><<<rows*(k/64)/64,128>>>(
            reinterpret_cast<unsigned*>(codes),reinterpret_cast<unsigned*>(scales),cache);
        auto op=n==1 ? fp::decode::product<k,1,stripe> :
                n==2 ? fp::decode::product<k,2,stripe> : fp::decode::product<k,8,stripe>;
        auto x=reinterpret_cast<unsigned*>(input);
        check(cudaMemset(output,0xff,(rows*8+1)*sizeof(B)));
        op<<<rows/32,64>>>(cache,x,x+n*k/8,w.alpha,output,rows,n);
        check(cudaGetLastError());
        gemm.packed_product(w,ref,rows,k,n,input);
        std::vector<unsigned short> a(8*rows+1),b(8*rows+1,0xffff);
        check(cudaMemcpy(a.data(),output,a.size()*2,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(),ref,n*rows*2,cudaMemcpyDeviceToHost));
        if(a!=b) throw std::runtime_error("SM120 decode projection differs from cuBLASLt");
    }
    for(void* p:std::vector<void*>{codes,scales,cache,input,output,ref}) check(cudaFree(p));
}

int main() {
    auto workspace=allocate<unsigned char>(fp::Gemm::workspace_bytes);
    {
        fp::Gemm gemm;
        gemm.prepare(workspace);
        verify(gemm,6144);
        verify(gemm,19456);
        verify<4096,32>(gemm,2560);
        verify<9728,32>(gemm,2560);
    }
    check(cudaFree(workspace));
    puts("NVFP4 QKV, gate/up, output and down matched cuBLASLt in 128 cases");
}
