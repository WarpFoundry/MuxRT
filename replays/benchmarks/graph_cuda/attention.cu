// Compare actual staged and direct CUDA launches, with noncontiguous KV pages.
#define main graph_worker_main
#include "../../../extensions/graph-cuda/worker.cu"
#undef main
#include <random>

namespace graph {
template<int Width> void verify_staging() {
    constexpr int heads=6, n=heads*Width, kv=2*Width, pages=65;
    B *q,*keys,*values,*direct,*staged;
    const B **kd, **vd;
    constexpr int elements=pages*Prefix::page_rows*kv;
    check(cudaMallocManaged(&q,n*sizeof(B)));
    check(cudaMallocManaged(&keys,elements*sizeof(B)));
    check(cudaMallocManaged(&values,elements*sizeof(B)));
    check(cudaMallocManaged(&kd,pages*sizeof(B*)));
    check(cudaMallocManaged(&vd,pages*sizeof(B*)));
    check(cudaMallocManaged(&direct,n*sizeof(B)));
    check(cudaMallocManaged(&staged,n*sizeof(B)));
    std::mt19937 rng(757);
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<n;++i) q[i]=sample();
    for (int i=0;i<elements;++i) {
        keys[i]=sample();
        values[i]=sample();
    }
    for (int i=0;i<pages;++i) {
        kd[i]=keys+(pages-1-i)*Prefix::page_rows*kv;
        vd[i]=values+((7*i)%pages)*Prefix::page_rows*kv;
    }
    TokenRows<B> k{nullptr,kd,Prefix::page_rows},v{nullptr,vd,Prefix::page_rows};
    int tested=0;
    for (int length:{1,2,15,16,17,63,127,128,129,255,256,511,512,513,527,640,1024,1025}) {
        bool fits=stage_values<Width>(length);
        require(!fits || (length<=1024 && (Width==128 || length>=128)),"invalid dispatch");
        if (!fits) continue;
        check(cudaMemset(staged,0xff,n*sizeof(B)));
        causal_attention<1><<<heads,256,length*sizeof(float)>>>(q,k,v,direct,n,kv,Width,length-1,length);
        check(cudaGetLastError());
        causal_attention<1,Width><<<dim3(heads,1,Width/ValueStage::features),
            ValueStage::threads,ValueStage::bytes(length)>>>(q,k,v,staged,n,kv,Width,length-1,length);
        check(cudaDeviceSynchronize());
        require(!std::memcmp(direct,staged,n*sizeof(B)),"attention output mismatch");
        ++tested;
    }
    require(tested>0,"no supported staging shapes");
    std::cout<<"width "<<Width<<" matched "<<tested<<" context lengths\n";
    for (auto* p:{q,keys,values,direct,staged}) check(cudaFree(p));
    check(cudaFree(kd));
    check(cudaFree(vd));
}
}

int main() {
    graph::verify_staging<64>();
    graph::verify_staging<128>();
}
