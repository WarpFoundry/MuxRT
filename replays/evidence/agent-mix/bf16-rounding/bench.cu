#include <stdexcept>
#include <cstdio>
#include <vector>
#include "ops.cuh"
using namespace dense;
template<class F> float timeit(F f) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for (int i=0;i<12;++i) f();
    check(cudaEventRecord(a));
    for (int i=0;i<300;++i) f();
    check(cudaEventRecord(b));check(cudaEventSynchronize(b));float ms;
    check(cudaEventElapsedTime(&ms,a,b));check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    return ms*1000/300;
}
template<bool C> void test(unsigned h,unsigned n) {
    const unsigned rows=(n+31)/32*32,size=rows*h;
    float *x,*y; B *w,*dest;
    check(cudaMallocManaged(&x,size*4));check(cudaMallocManaged(&y,size*4));
    check(cudaMallocManaged(&dest,size*4));check(cudaMallocManaged(&w,h*2));
    for (unsigned i=0;i<h;++i) w[i]=cosf(i*.17f);
    for (unsigned i=0;i<size;++i) x[i]=sinf(i*.07f);
    auto base=timeit([&]{
        normalize(x,w,y,h,n,1e-6f);
        split<true,C><<<size/256,256>>>(y,dest,h*n,size);
    });
    std::vector<B> ref(dest,dest+size*(1+C));
    auto variant=[&](auto f){
        check(cudaMemset(dest,0xff,size*4));
        float us=timeit(f);
        if(memcmp(dest,ref.data(),ref.size()*2)) throw std::runtime_error("packed RMS mismatch");
        return us;
    };
    auto shared=variant([&]{normalize_packed<C>(x,w,dest,y,h,n,1e-6f);});
    printf("%d,%u,%u,%.3f,%.3f\n",C,h,n,base,shared);
    check(cudaFree(x));check(cudaFree(y));check(cudaFree(dest));check(cudaFree(w));
}
int main(){
    puts("correct,width,rows,separate_us,fused_us");
    for(unsigned h:{1024,2048,2560}) for(unsigned n:{17,32,58,96,118,156,192,207,245,256,511}){
        test<true>(h,n);test<false>(h,n);
    }
}
