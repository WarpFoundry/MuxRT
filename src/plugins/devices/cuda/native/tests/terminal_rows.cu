// Exercise selection, independent qualification and fallback without a model.
#include <muxrt/terminal_rows.cuh>
#include <cassert>
#include <cstdio>
#include <vector>

using B=__nv_bfloat16;
constexpr unsigned hidden=256, channels=512, capacity=41;
void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> T* buffer(unsigned count) {
    T* p;
    check(cudaMallocManaged(&p,count*sizeof(T)));
    return p;
}

__global__ void add(const B* input,float* x,bool corrupt) {
    const unsigned row=blockIdx.x,i=threadIdx.x;
    const auto p=input+row*channels+i;
    x[row*hidden+i]+=float(p[0])+float(p[hidden]);
    if (corrupt && !row && !i) x[0]+=1.f;
}

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto x=buffer<float>((capacity+1)*hidden), tmp=buffer<float>(4*hidden);
    auto context=buffer<B>(capacity*channels), input=buffer<B>(4*channels);
    auto flag=buffer<unsigned>(1);
    muxrt::cuda::TerminalRows<4,capacity> plan;
    for(unsigned r=0;r<capacity;++r) for(unsigned i=0;i<channels;++i)
        context[r*channels+i]=B(r+1+i/hidden);
    auto run=[&](std::vector<unsigned> ends,bool corrupt,std::vector<unsigned> expected) {
        for(unsigned i=0;i<(capacity+1)*hidden;++i) x[i]=float(i);
        const unsigned n=ends.back();
        std::vector<unsigned> calls;
        plan.run<hidden,channels>(n,ends.data(),ends.size(),x,context,tmp,input,flag,
            [&](unsigned rows,const B* in,float* dst) {
                calls.push_back(rows);
                add<<<rows,hidden,0,stream>>>(in,dst,corrupt && rows!=n);
            },stream);
        check(cudaStreamSynchronize(stream));
        assert(calls==expected);
        for(unsigned r=0;r<=capacity;++r) {
            bool touched=r<n && calls.back()==n;
            for(auto end:ends) touched|=r+1==end;
            for(unsigned j=0;j<hidden;++j) {
                const auto i=r*hidden+j;
                assert(x[i]==float(i)+(touched ? 2*r+3 : 0));
            }
        }
    };
    assert(!plan.selected(41,1) && !plan.selected(42,1) && !plan.selected(41,5));
    run({41},false,{2,41});
    assert(plan.selected(41,1) && !plan.selected(41,2));
    run({41},false,{2});
    run({9,41},true,{2,41});
    assert(!plan.selected(41,2));
    run({13,41},false,{41});
    run({3,6,41},false,{3,41});
    run({1,40,41},false,{3});
    run({1,3,20,41},false,{4,41});
    run({2,8,9,41},false,{4});
    run({2,8,9,40},true,{4,40});
    assert(plan.selected(41,4) && !plan.selected(40,4));
    run({2,8,9,40},false,{40});
    for(auto invalid:std::vector<std::vector<unsigned>>{{0,41},{7,7,41},{9,2,41},{42},{1,2,3,4,41}}) {
        try { run(invalid,false,{}); assert(false); }
        catch(const std::invalid_argument&) {}
    }
    check(cudaStreamDestroy(stream));
    for(void* p:std::vector<void*>{x,tmp,context,input,flag}) check(cudaFree(p));
    puts("Terminal rows: width, offsets, qualification, guard and fallback passed");
}
