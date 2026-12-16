#include <muxrt/bf16_swiglu.cuh>
#include <muxrt/cuda_device_profile.hpp>
#include <cassert>
#include <cstdio>
using B=__nv_bfloat16;

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Exercise every finite BF16 gate bit pattern, including signed zeros.
__global__ void fill(B* input,unsigned width,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned offset=i/(width*2)*width+i%width;
    unsigned bits=(offset*137+seed+(i/width%2)*11111)&65535;
    if ((bits&0x7f80)==0x7f80) bits=0;
    input[i]=__ushort_as_bfloat16(bits);
}
__global__ void verify(const B* input,const B* output,unsigned width,unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const B* pair=input+i+(i/width)*width;
    const float gate=float(pair[0]);
    const B expected=__float2bfloat16(__fdividef(gate,1.f+expf(-gate))*float(pair[width]));
    if (__bfloat16_as_ushort(expected)!=__bfloat16_as_ushort(output[i])) atomicAdd(errors,1u);
}

template<unsigned Width>
void exercise(cudaStream_t stream) {
    constexpr unsigned max_rows=513;
    B *input,*output;
    unsigned* errors;
    check(cudaMalloc(&input,max_rows*Width*2*sizeof(B)));
    check(cudaMalloc(&output,(max_rows*Width+8)*sizeof(B)));
    check(cudaMalloc(&errors,sizeof(unsigned)));
    check(cudaMemsetAsync(errors,0,sizeof(unsigned),stream));
    muxrt::cuda::Bf16SwiGLU site;
    muxrt_cuda_device_v1 hardware{};
    check(muxrt::cuda::inspect_device(hardware));
    check(site.prepare(Width,&hardware));
    assert(!site.can_compare(Width*2,max_rows));
#ifdef MUXRT_FLASHINFER_ACTIVATION
    assert(site.can_compare(Width,UINT32_MAX));
#else
    assert(!site.can_compare(Width,max_rows));
#endif
    for (unsigned n:{1u,31u,32u,63u,128u,513u}) {
        const unsigned count=n*Width;
        auto prepare=[&](unsigned seed) {
            fill<<<count/128,256,0,stream>>>(input,Width,seed);
            check(cudaMemsetAsync(output,0xff,(count+8)*sizeof(B),stream));
        };
        auto verify_output=[&]() {
            verify<<<count/256,256,0,stream>>>(input,output,Width,errors);
            uint4 guard;
            unsigned diff;
            check(cudaMemcpyAsync(&guard,output+count,16,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(&diff,errors,4,cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            assert(!diff && (guard.x&guard.y&guard.z&guard.w)==UINT32_MAX);
        };
#ifdef MUXRT_FLASHINFER_ACTIVATION
        // Check the external kernel even on devices where this row count
        // is too small to reach its occupancy threshold.
        prepare(923);
        flashinfer::activation::act_and_mul_kernel<B,muxrt::cuda::swiglu_detail::silu,8>
            <<<n,256,0,stream>>>(output,input,Width);
        verify_output();
#endif
        for (unsigned pass=0;pass<7;++pass) {
            prepare(pass*997);
            site.begin();
            site.run<Width>(input,output,n,stream);
            verify_output();
            site.finish();
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        site.run<Width>(input,output,n,stream,false);
        check(cudaStreamEndCapture(stream,&graph));
        size_t nodes=0;
        check(cudaGraphGetNodes(graph,nullptr,&nodes));
        assert(nodes==1);
        check(cudaGraphInstantiate(&exec,graph,0));
        prepare(29171);
        check(cudaGraphLaunch(exec,stream));
        verify_output();
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    for (unsigned n:{0u,1u,UINT32_MAX}) {
        bool rejected=false;
        try { site.run<Width>(input+(n==1),output,n,stream); }
        catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    bool overlap=false;
    try { site.run<Width>(input,input+8,1,stream); }
    catch (const std::invalid_argument&) { overlap=true; }
    assert(overlap);
    check(cudaFree(input));
    check(cudaFree(output));
    check(cudaFree(errors));
}

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    exercise<512>(stream);
    exercise<3072>(stream);
    exercise<8192>(stream);
    exercise<9728>(stream);
    check(cudaStreamDestroy(stream));
    puts("BF16 SwiGLU: 24 shapes, exact output, guard and graph checks passed");
}
