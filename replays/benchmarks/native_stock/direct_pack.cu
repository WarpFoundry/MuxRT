// Audit every attainable nonnegative BF16 magnitude and positive E4M3
// block scale for a checkpoint global scale. Signs use the same thresholds.
#include <muxrt/nvfp4.cuh>
#include <cstdio>
#include <cstdlib>

using namespace muxrt::cuda::nvfp4;
constexpr unsigned peaks=0x7f80, groups=127;

void check(cudaError_t status) {
    if(status!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void limits(const float* globals,unsigned* bounds) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=__uint_as_float(i<<16);
    __nv_fp8_e4m3 scale((v/6.f)*globals[blockIdx.y]);
    atomicMax(bounds+blockIdx.y*groups+scale.__x,i+1);
}

__global__ void audit(const float* globals,const unsigned* bounds,unsigned* counts) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned slot=blockIdx.y*groups+blockIdx.z;
    if(i>=bounds[slot] || !blockIdx.z) return;
    float v=__uint_as_float(i<<16),g=globals[blockIdx.y];
    __nv_fp8_e4m3 s;
    s.__x=blockIdx.z;
    float scale=float(s);
    float factor=reciprocal(scale*reciprocal(g));
    unsigned old=__nv_cvt_float_to_fp4(v*factor,__NV_E2M1,cudaRoundNearest);
    unsigned direct=__nv_cvt_float_to_fp4(__fdiv_rn(v*g,scale),__NV_E2M1,cudaRoundNearest);
    // The exact products fit in FP64. Compare against adjacent midpoints
    // without division, selecting the even code on an exact tie.
    double x=double(v)*g;
    unsigned ref=(x>0.25*scale)+(x>=0.75*scale)+(x>1.25*scale)+(x>=1.75*scale)
                +(x>2.5*scale)+(x>=3.5*scale)+(x>5.*scale);
    if(old!=ref) atomicAdd(counts+slot*2,1);
    if(direct!=ref) atomicAdd(counts+slot*2+1,1);
}

int main() {
    constexpr unsigned n=125, size=n*groups;
    float* globals;
    unsigned *bounds,*counts;
    check(cudaMallocManaged(&globals,n*sizeof(float)));
    check(cudaMallocManaged(&bounds,size*sizeof(unsigned)));
    check(cudaMallocManaged(&counts,2*size*sizeof(unsigned)));
    for(unsigned i=0;i<n;i++)
        if(std::scanf("%f",globals+i)!=1 || !(globals[i]>0)) return 1;
    check(cudaMemset(bounds,0,size*sizeof(unsigned)));
    check(cudaMemset(counts,0,2*size*sizeof(unsigned)));
    limits<<<dim3(peaks/128,n),128>>>(globals,bounds);
    check(cudaGetLastError());
    audit<<<dim3(peaks/128,n,groups),128>>>(globals,bounds,counts);
    check(cudaDeviceSynchronize());
    for(unsigned i=0;i<n;i++) {
        unsigned total=0,old=0,direct=0;
        for(unsigned j=1;j<groups;j++) {
            unsigned slot=i*groups+j;
            total+=bounds[slot];
            old+=counts[slot*2];
            direct+=counts[slot*2+1];
        }
        std::printf("[%.9g,%u,%u,%u]\n",globals[i],total,old,direct);
    }
    check(cudaFree(globals));
    check(cudaFree(bounds));
    check(cudaFree(counts));
}
