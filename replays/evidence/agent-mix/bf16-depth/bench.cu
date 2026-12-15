#include <stdexcept>
#include <cstdio>
#include <vector>
#include "ops.cuh"

using namespace dense;
__global__ void init(B* ptr,unsigned size) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) ptr[i]=float(int((i*32571u ^ (i>>7))%397)-198)/2097.9f;
}
template<class F> float timeit(F f) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for (int i=0;i<4;++i) f();
    check(cudaEventRecord(a));
    for (int i=0;i<35;++i) f();
    check(cudaEventRecord(b));check(cudaEventSynchronize(b));float ms;
    check(cudaEventElapsedTime(&ms,a,b));check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    return ms*1000/35;
}
template<bool G> void run(unsigned in,unsigned out,unsigned count) {
    B *x,*w,*y;float *a;
    unsigned padded=(count+31)/32*32, size=padded*out*4;
    check(cudaMalloc(&x,padded*in*4));check(cudaMalloc(&w,in*out*(G?4:2)));check(cudaMalloc(&y,size));
    check(cudaMalloc(&a,size));
    init<<<padded*in*2/256,256>>>(x,padded*in*2);init<<<in*out*(1+G)/256,256>>>(w,in*out*(1+G));
    Projections g={{w,a,out},{w+in*out,nullptr,G?out:0u},{}};
    dim3 grid(padded/32,out/(G?32:64));
    check(cudaMemset(G?(void*)y:(void*)a,0x3d,size));
    auto base=timeit([&]{prefill<true,G><<<grid,128>>>(g,x,in,count,false,y);});
    void* ptr=G?(void*)y:(void*)a;

    std::vector<char> ref(size),v(size);
    check(cudaMemcpy(ref.data(),ptr,size,cudaMemcpyDeviceToHost));
    printf("%d,%u,%u,%u,%.3f,",G,in,out,count,base);
    auto variant=[&](auto f){
        check(cudaMemset(ptr,0x3d,size));
        float us=timeit(f);
        check(cudaMemcpy(v.data(),ptr,size,cudaMemcpyDeviceToHost));
        printf("%.3f",us);
        if(v!=ref) throw std::runtime_error("different results");
    };
    variant([&]{
        prefill<true,G,true><<<dim3((count+15)/16,grid.y/2),128>>>(g,x,in,count,false,y);
    });
    printf("\n");fflush(stdout);
    for(void* p:std::vector<void*>{x,w,y,a})check(cudaFree(p));
}
int main(){
    puts("gated,input,output,rows,standard_us,wide_us");
    for(unsigned n:{33,48,65,80,106,135,144,175,207,240,497}){
        run<false>(2560,6144,n);
        run<false>(4096,2560,n);
        run<true>(2560,9728,n);
        run<false>(9728,2560,n);
        run<false>(1024,4096,n);
        run<false>(2048,1024,n);
        run<true>(1024,3072,n);
        run<false>(3072,1024,n);
    }
}
