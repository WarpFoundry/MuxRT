#include <cstdio>
#include <stdexcept>
#include <vector>
#include "ops.cuh"
#include "previous.cuh"

using namespace dense;

__global__ void fill_input(float* x,B* w,unsigned size,unsigned activations) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) w[i]=float(int((i*32571u ^ (i>>7))%397)-198)/479.9f;
    if (i<activations) x[i]=float(int((i*911u ^ (i>>6))%743)-371)/371.4f;
}

template<class F> float time_us(F launch) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i=0;i<4;++i) launch();
    check(cudaEventRecord(a));
    for (int i=0;i<35;++i) launch();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms,a,b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms*1000/35;
}

template<bool Correct>
void compare(unsigned in,unsigned out,unsigned count) {
    B *scratch,*w;
    float *x,*y;
    const unsigned old_rows=(count+63)/64*64, rows=(count+31)/32*32;
    check(cudaMalloc(&x,count*in*sizeof(float)));
    check(cudaMalloc(&scratch,old_rows*in*2*sizeof(B)));
    check(cudaMalloc(&w,in*out*sizeof(B)));
    check(cudaMalloc(&y,old_rows*out*sizeof(float)));
    fill_input<<<in*out/256,256>>>(x,w,in*out,count*in);
    Projections g={{w,y,out},{},{}};
    std::vector<float> ref(old_rows*out),actual(old_rows*out);
    auto capture=[&](bool legacy, bool residual, std::vector<float>& dest) {
        unsigned padded=(legacy ? old_rows : rows)*in;
        split<true,Correct><<<padded/256,256>>>(x,scratch,count*in,padded);
        check(cudaMemset(y,0x3d,dest.size()*sizeof(float)));
        const dim3 old_grid=Correct ? dim3(out/64,old_rows/64) : dim3(old_rows/64,out/64);
        float us=legacy ? time_us([&]{previous<Correct><<<old_grid,128>>>(g,scratch,in,count,residual);})
                        : time_us([&]{prefill<Correct><<<dim3(rows/32,out/64),128>>>(g,scratch,in,count,residual);});
        check(cudaMemcpy(dest.data(),y,dest.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return us;
    };
    for (bool residual:{false,true}) {
        float a=capture(true,residual,ref);
        float b=capture(false,residual,actual);
        if (memcmp(actual.data(),ref.data(),ref.size()*sizeof(float)))
            throw std::runtime_error("changed score or row tail");
        printf("%u,%u,%u,%d,%d,%.3f,%.3f\n",in,out,count,Correct,residual,a,b);
    }
    check(cudaFree(x));
    check(cudaFree(scratch));
    check(cudaFree(y));
    check(cudaFree(w));
}

int main() {
    puts("in,out,count,correct,residual,old_us,new_us");
    for (unsigned count:{17,58,96,120,178,207,245}) {
        for (auto p:std::vector<std::pair<int,int>>{{2560,6144},{4096,2560},{2560,19456},{9728,2560}}) {
            compare<true>(p.first,p.second,count);
            compare<false>(p.first,p.second,count);
        }
    }
}
