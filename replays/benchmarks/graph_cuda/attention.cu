// Compare actual staged and direct CUDA launches, with noncontiguous KV pages.
#define main graph_worker_main
#include "../../../extensions/graph-cuda/worker.cu"
#undef main
#include <random>

namespace graph {
template<int Width> void verify_grouped() {
    constexpr int heads=4, n=heads*Width, kv=2*Width, cap=1024;
    B *q,*k,*v,*direct,*grouped;
    check(cudaMallocManaged(&q,8*n*sizeof(B)));
    check(cudaMallocManaged(&k,cap*kv*sizeof(B)));
    check(cudaMallocManaged(&v,cap*kv*sizeof(B)));
    check(cudaMallocManaged(&direct,8*n*sizeof(B)));
    check(cudaMallocManaged(&grouped,8*n*sizeof(B)));
    std::mt19937 rng(915);
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<8*n;++i) q[i]=sample();
    for (int i=0;i<cap*kv;++i) {
        k[i]=sample();
        v[i]=sample();
    }
    for (int first:{0,8,16,120,128,504,512,1016}) {
        int end=first+8, stride=end+2;
        causal_attention<1><<<dim3(heads,8),256,end*sizeof(float)>>>(
            q,{k},{v},direct,n,kv,Width,first,end);
        check(cudaGetLastError());
        direct_kernel(Width,end)<<<dim3(heads,8),32*tail_warps(Width,end,8),end*sizeof(float)>>>(
            q,{k},{v},grouped,n,kv,Width,first,end);
        check(cudaDeviceSynchronize());
        require(!std::memcmp(direct,grouped,8*n*sizeof(B)),"direct tail mismatch");
        auto launch=[&](){
            causal_attention<8,Width><<<heads,256,8*stride*sizeof(float)>>>(
                q,{k},{v},grouped,n,kv,Width,first,stride);
            check(cudaDeviceSynchronize());
        };
        launch();
        require(!std::memcmp(direct,grouped,8*n*sizeof(B)),"grouped attention mismatch");
        for (int r=1;r<8;++r) {
            int index=(first+r)*kv+(r*17)%Width;
            B saved=v[index];
            for (float poison:{INFINITY,-INFINITY,NAN}) {
                v[index]=B(poison);
                launch();
                require(!std::memcmp(direct,grouped,r*n*sizeof(B)),"future value leaked");
                require(!std::isfinite(float(grouped[r*n+index%Width])),"visible poison lost");
            }
            v[index]=saved;
        }
    }
    for (auto* p:{q,k,v,direct,grouped}) check(cudaFree(p));
    std::cout<<"width "<<Width<<" verified grouped tails and masked nonfinite values\n";
}

// Distinct, permuted page directories and uneven visible extents in one grid.
// Unwritten output rows stay poisoned so extra grid rows cannot silently write.
template<int Width, int Queries> void verify_mixed() {
    constexpr int heads=4, n=heads*Width, kv=2*Width, pages=11, requests=4;
    constexpr int total=pages*requests, rows=2*Queries, elements=total*Prefix::page_rows*kv;
    constexpr int size=requests*rows*n;
    B *q,*keys,*values,*direct,*joined;
    const B **kd, **vd;
    check(cudaMallocManaged(&q,size*sizeof(B)));
    check(cudaMallocManaged(&keys,elements*sizeof(B)));
    check(cudaMallocManaged(&values,elements*sizeof(B)));
    check(cudaMallocManaged(&kd,total*sizeof(B*)));
    check(cudaMallocManaged(&vd,total*sizeof(B*)));
    check(cudaMallocManaged(&direct,size*sizeof(B)));
    check(cudaMallocManaged(&joined,size*sizeof(B)));
    std::mt19937 rng(812);
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<size;++i) q[i]=sample();
    for (int i=0;i<elements;++i) {
        keys[i]=sample();
        values[i]=sample();
    }
    for (int i=0;i<total;++i) {
        kd[i]=keys+((7*i)%total)*Prefix::page_rows*kv;
        vd[i]=values+(total-i-1)*Prefix::page_rows*kv;
    }
    check(cudaMemset(direct,0xff,size*sizeof(B)));
    check(cudaMemset(joined,0xff,size*sizeof(B)));
    const int starts[]={0,8,16,120};
    AttentionBatch grid{};
    int stride=0;
    for (int i=0;i<requests;++i) {
        int count=(1+i%2)*Queries, first=starts[i], offset=i*rows*n;
        int pitch=first+count+(Queries==8 ? 2 : 0);
        stride=std::max(stride,pitch);
        TokenRows<B> k{nullptr,kd+i*pages},v{nullptr,vd+i*pages};
        grid.rows[i]={q+offset,k,v,joined+offset,first,count};
        causal_attention<Queries><<<dim3(heads,count/Queries),256,Queries*pitch*sizeof(float)>>>(
            q+offset,k,v,direct+offset,n,kv,Width,first,pitch);
        check(cudaGetLastError());
    }
    batch_attention<Queries><<<dim3(heads,2,requests),256,Queries*stride*sizeof(float)>>>(
        grid,n,kv,Width,stride);
    check(cudaDeviceSynchronize());
    require(!std::memcmp(direct,joined,size*sizeof(B)),"mixed KV page or grid extent mismatch");
    for (auto* p:{q,keys,values,direct,joined}) check(cudaFree(p));
    check(cudaFree(kd));
    check(cudaFree(vd));
    std::cout<<"width "<<Width<<" queries "<<Queries<<" matched four paged requests\n";
}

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
    TokenRows<B> k{nullptr,kd},v{nullptr,vd};
    if constexpr (Width==64) {
        require(direct_kernel(64,128)==direct_attention<64> && direct_kernel(64,129)==causal_attention<1>
                && direct_kernel(128,32)==causal_attention<1>,"incorrect short attention dispatch");
        for (int length=1;length<=128;++length) {
            causal_attention<1><<<heads,256,length*sizeof(float)>>>(q,k,v,direct,n,kv,Width,length-1,length);
            check(cudaGetLastError());
            direct_kernel(Width,length)<<<heads,32*tail_warps(Width,length),length*sizeof(float)>>>(
                q,k,v,staged,n,kv,Width,length-1,length);
            check(cudaDeviceSynchronize());
            require(!std::memcmp(direct,staged,n*sizeof(B)),"short paged attention mismatch");
        }
    }
    int tested=0;
    for (int length:{1,2,15,16,17,63,127,128,129,191,192,193,207,208,209,255,256,511,512,513,527,640,1024,1025}) {
        bool fits=stage_values<Width>(length);
        require(!fits || (length<=1024 && (Width==128 || length>=128)),"invalid dispatch");
        if (!fits) continue;
        check(cudaMemset(staged,0xff,n*sizeof(B)));
        causal_attention<1><<<heads,256,length*sizeof(float)>>>(q,k,v,direct,n,kv,Width,length-1,length);
        check(cudaGetLastError());
        staged_kernel<Width>(length)<<<dim3(heads,1,Width/ValueStage::features),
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
    graph::require(graph::tail_warps(64,5,5)==1 && graph::tail_warps(64,5)==4 &&
                   graph::tail_warps(64,64)==4 && graph::tail_warps(64,65)==5 &&
                   graph::tail_warps(128,16,1)==0, "wrong attention tail geometry");
    graph::verify_mixed<64,1>();
    graph::verify_mixed<64,8>();
    graph::verify_mixed<128,1>();
    graph::verify_mixed<128,8>();
    graph::verify_grouped<64>();
    graph::verify_grouped<128>();
    graph::verify_staging<64>();
    graph::verify_staging<128>();
}
