// Compare the same BF16 rows across workspace allowances and batch sizes.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <utility>
#include <stdexcept>

using B=__nv_bfloat16;
template<class T> void check(T status) {
    if(status) throw std::runtime_error(std::to_string(int(status)));
}
template<class T> T* alloc(unsigned n) {
    T* p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
__global__ void init(B* dest,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned x=i+seed;
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    x^=x>>16;
    dest[i]=__ushort_as_bfloat16((x&0x807fu)|((120+(x>>16)%9)<<7));
}
__global__ void compare(const B* output,const B* reference,unsigned* errors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(__bfloat16_as_ushort(output[i])!=__bfloat16_as_ushort(reference[i])) atomicAdd(errors,1u);
}

int main(int argc,char** argv) {
    if(argc>2 || (argc==2 && std::strcmp(argv[1],"--strict"))) return 2;
    cublasHandle_t handle;
    check(cublasCreate(&handle));
    if(argc==2) check(cublasSetMathMode(handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    check(cublasSetStream(handle,cudaStreamPerThread));
    auto workspace=alloc<char>(4<<20);
    auto weight=alloc<B>(19456*2560),input=alloc<B>(1024*9728);
    auto ref=alloc<B>(1024*19456),out=alloc<B>(1024*19456);
    auto errors=alloc<unsigned>(1);
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    init<<<19456*10,256>>>(weight,71);
    init<<<1024*38,256>>>(input,123456789);
    const float one=1,zero=0;
    for(auto dims : {std::pair{6144,2560},std::pair{2560,4096},std::pair{19456,2560},std::pair{2560,9728}}) {
        const int m=dims.first,k=dims.second;
        auto product=[&](int n,B* dst) {
            check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,weight,CUDA_R_16BF,k,
                               input,CUDA_R_16BF,k,&zero,dst,CUDA_R_16BF,m,CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        check(cublasSetWorkspace(handle,workspace,0));
        product(1024,ref);
        for(int n : {1,2,8,16,32,52,64,96,125,126,128,159,192,224,250,251,256,267,320,480,512,751,796,960}) {
            for(int kib : {0,64,256,512,1024,2048,4096}) {
                check(cublasSetWorkspace(handle,workspace,kib*1024));
                product(n,out);
                check(cudaMemsetAsync(errors,0,sizeof(unsigned)));
                compare<<<n*m/256,256>>>(out,ref,errors);
                unsigned count;
                check(cudaMemcpy(&count,errors,sizeof(count),cudaMemcpyDeviceToHost));
                std::array<float,7> times;
                for(auto& us:times) {
                    check(cudaEventRecord(start));
                    for(int i=0;i<10;++i) product(n,out);
                    check(cudaEventRecord(end));
                    check(cudaEventSynchronize(end));
                    check(cudaEventElapsedTime(&us,start,end));
                    us*=100;
                }
                std::sort(times.begin(),times.end());
                printf("%d %d %d %d %u %.4f\n",m,k,n,kib,count,times[3]);
            }
            fflush(stdout);
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for(void* p:std::array<void*,6>{workspace,weight,input,ref,out,errors}) check(cudaFree(p));
    check(cublasDestroy(handle));
}
