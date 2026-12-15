#include <muxrt/paged_attention.cuh>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace muxrt::cuda;

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> T* alloc(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr,n*sizeof(T)));
    return ptr;
}

template<class F> float time_us(F launch) {
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int i=0;i<5;++i) launch();
    check(cudaEventRecord(start));
    for (int i=0;i<50;++i) launch();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms,start,stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms*1000/50;
}

template<int D> void run(unsigned heads,unsigned kv) {
    AttentionPlan plan;
    check(plan.prepare<D>(heads,kv,16));
    auto pos=alloc<Position>(256);
    auto pages=alloc<unsigned>(64);
    auto q=alloc<float>(256*heads*D);
    auto out=alloc<float>(256*heads*D);
    auto k=alloc<float>(1024*kv*D);
    auto v=alloc<float>(1024*kv*D);
    auto next=alloc<float>(256*kv*D);
    for (unsigned i=0;i<64;++i) pages[i]=i*13%64;
    for (int i=0;i<int(256*heads*D);++i) q[i]=float((i*13^i/128)%190-95)/95;
    for (int i=0;i<int(1024*kv*D);++i) {
        k[i]=float((i*173^i/32)%191-95)/95;
        v[i]=float((i*97^i/8)%189-94)/94;
        if (i<int(256*kv*D)) next[i]=k[i];
    }
    for (unsigned i=0;i<256;++i) pos[i]={0,768+i};
    for (int i=0;i<256;++i)
        check(paged_attention<D>(pos,pages,16,q,next,next,k,v,out,256,heads,kv));
    check(cudaDeviceSynchronize());
    for (unsigned offset:{0,768}) for (unsigned n:{2,4,8,16,32,58,96,156,192,256}) {
        for (unsigned i=0;i<n;++i) pos[i]={0,offset+i};
        auto baseline=[&]{check(paged_attention<D>(pos,pages,16,q,next,next,k,v,out,n,heads,kv));};
        auto selected=[&]{check(planned_attention<D>(pos,pages,16,q,next,next,k,v,out,n,heads,kv,nullptr,plan));};
        baseline();
        check(cudaDeviceSynchronize());
        std::vector<float> ref(out,out+n*heads*D);
        check(cudaMemset(out,0xff,ref.size()*sizeof(float)));
        selected();
        check(cudaDeviceSynchronize());
        if (memcmp(ref.data(),out,ref.size()*sizeof(float))) throw std::runtime_error("attention changed");
        float before[7],after[7];
        for (int i=0;i<7;++i) {
            if (i%2==0) before[i]=time_us(baseline);
            after[i]=time_us(selected);
            if (i%2!=0) before[i]=time_us(baseline);
        }
        std::sort(before,before+7);
        std::sort(after,after+7);
        printf("%d,%u,%u,%u,%u,%u,%u,%u,%d,%d,%d,%zu,%.3f,%.3f\n",D,heads,kv,offset,n,
               plan.group,plan.unroll,plan.min_tokens,plan.profile.sms,plan.profile.blocks_per_sm,
               plan.profile.registers_per_thread,plan.profile.shared_bytes,before[3],after[3]);
    }
    check(cudaFree(pos)); check(cudaFree(pages)); check(cudaFree(q)); check(cudaFree(out));
    check(cudaFree(k)); check(cudaFree(v)); check(cudaFree(next));
}

int main() {
    puts("dim,heads,kv,offset,rows,group,unroll,min_tokens,sms,blocks_per_sm,registers,shared_bytes,static_us,planned_us");
    run<128>(32,8);
    run<128>(16,2);
    run<128>(16,8);
    run<64>(9,3);
    run<64>(16,4);
}
