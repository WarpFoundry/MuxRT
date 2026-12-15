#include "prefill.cuh"
using namespace dense;

// Both arguments are BF16 arrays in the same column order.
extern "C" int projection(unsigned rows,unsigned cols,unsigned width,
                          const B* x,const B* w,float* y) {
    Projections group{{w,y,cols},{},{}};
    prefill<false><<<dim3((rows+31)/32,cols/64),128>>>(group,x,width,rows,false);
    return cudaGetLastError();
}
