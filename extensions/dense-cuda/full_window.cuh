#pragma once
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_span.cuh>
#include <muxrt/bf16_split.cuh>
#include "ops.cuh"

// Qwen3-4B BF16 and NVFP4 plans. The shape guard in Checkpoint fixes all block widths.
// Keep the matrix reductions, RMS order and rotary rounding in one plan.
namespace dense::window {
__device__ inline float bf(float x) { return float(B(x)); }

// Reduce eight adjacent elements per lane. Explicitly round the squares
// before addition for the input norm following an MLP residual.

__global__ void grouped_rms(const float* x,Matrix weight,float* y,float eps) {
    unsigned lane=threadIdx.x;
    unsigned d=lane*8;
    unsigned offset=blockIdx.x*2560+d;
    float v[8]={};
    if (d<2560) {
        #pragma unroll
        for (int i=0;i<8;++i) v[i]=x[offset+i];
    }
    float a[8];
    #pragma unroll
    for (int i=0;i<8;++i) a[i]=__fmul_rn(v[i],v[i]);
    #pragma unroll
    for(int step : {2,4,1}) {
        #pragma unroll
        for (int i=0;i<8;++i) if(!(i&step)) a[i]+=a[i+step];
    }
    float total=a[0];
    #pragma unroll
    for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    __shared__ float sums[16];
    if (lane%32==0) sums[lane/32]=total;
    __syncthreads();
    total=sums[lane%16];
    #pragma unroll
    for(int step=8;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    float scale=rsqrtf(__fdividef(total,2560.f)+eps);
    if (d<2560) {
        #pragma unroll
        for (int i=0;i<8;++i)
            y[offset+i]=bf(v[i]*scale*__bfloat162float(weight[d+i]));
    }
}

// The embedding and post-attention residual use three 1024-wide stripes.
__global__ void post_rms(const float* x,Matrix weight,float* y,float eps) {
    const unsigned d=threadIdx.x*4;
    x+=blockIdx.x*2560;
    y+=blockIdx.x*2560;
    float a[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float first=x[d+i],second=x[d+i+1024];
        float sum=__fmaf_rn(first,first,__fmul_rn(second,second));
        if(d<512) {
            float last=x[d+i+2048];
            sum=__fmaf_rn(last,last,sum);
        }
        a[i]=sum;
    }
    float total=(a[0]+a[2])+(a[1]+a[3]);
    #pragma unroll
    for(int step=16;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    __shared__ float sums[8];
    if (threadIdx.x%32==0) sums[threadIdx.x/32]=total;
    __syncthreads();
    total=sums[threadIdx.x%8];
    #pragma unroll
    for(int step=4;step;step/=2) total+=__shfl_xor_sync(0xffffffff,total,step);
    float scale=rsqrtf(__fdividef(total,2560.f)+eps);
    #pragma unroll
    for (int j=0;j<3;++j) for(int i=0;i<4;++i) {
        unsigned t=j*1024+d+i;
        if(t<2560) y[t]=bf(x[t]*scale*__bfloat162float(weight[t]));
    }
}
__global__ void rotate(float* q, float* k, Matrix q_norm, Matrix k_norm,
                              const muxrt::cuda::Position* pos, unsigned heads,
                              float eps, float theta) {
    const unsigned d = threadIdx.x, dim = blockDim.x;
    const bool query = blockIdx.y < heads;
    const unsigned stride = query ? heads : gridDim.y-heads;
    const unsigned head = query ? blockIdx.y : blockIdx.y-heads;
    float* x = (query ? q : k) + (blockIdx.x*stride+head)*dim;
    Matrix weight = query ? q_norm : k_norm;
    float value = x[d];
    __shared__ float data[128];
    {
        float total=value*value;
        // Reduce eight adjacent dimensions before combining the 16 groups.
        #pragma unroll
        for (int step : {2,4,1})
            total+=__shfl_xor_sync(0xffffffff,total,step);
        if (d%8==0) data[d/8]=total;
        __syncthreads();
        total=data[d%16];
        __syncthreads();
        #pragma unroll
        for (int step=8;step;step/=2)
            total+=__shfl_xor_sync(0xffffffff,total,step);
        value=value*rsqrtf(total/dim+eps)*__bfloat162float(weight[d]);
    }
    data[d] = value;
    __syncthreads();
    const unsigned half_dim = dim/2;
    if (d < half_dim) {
        float s, c;
        sincosf(pos[blockIdx.x].index * (1.f/powf(theta, float(d)/half_dim)), &s, &c);
        c=bf(c); s=bf(s);
        const float a = data[d], b = data[d+half_dim];
        x[d] = bf(__fmaf_rn(c,a,-__fmul_rn(s,b)));
        x[d+half_dim] = bf(__fmaf_rn(c,b,__fmul_rn(s,a)));
    }
}

__global__ void combine(const B* y,float* residual,bool carry,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) residual[i]=(carry?residual[i]:bf(residual[i]))+__bfloat162float(y[i]);
}

__global__ void scatter_qkv(const B* in,float* q,float* k,float* v,unsigned qd,unsigned kd) {
    unsigned col=blockIdx.y*256+threadIdx.x;
    unsigned row=blockIdx.x;
    float value=__bfloat162float(in[row*(qd+2*kd)+col]);
    if(col<qd) q[row*qd+col]=value;
    else if(col<qd+kd) k[row*kd+col-qd]=value;
    else v[row*kd+col-qd-kd]=value;
}

__global__ void activate(const B* in,B* out,unsigned width) {
    unsigned col=blockIdx.y*256+threadIdx.x;
    unsigned row=blockIdx.x;
    auto src=in+row*2*width+col;
    float a=__bfloat162float(src[0]);
    out[row*width+col]=__float2bfloat16(__fdividef(a,1.f+expf(-a))*__bfloat162float(src[width]));
}


__global__ void activate_scalar(float* gate,const float* up) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    gate[i]=bf(__fdividef(gate[i],1.f+expf(-gate[i]))*up[i]);
}

class Plan {
    muxrt::cuda::Bf16Gemm gemm;
#ifdef MUXRT_DENSE_NVFP4
    muxrt::cuda::nvfp4::Gemm fp4;
#endif
public:
    template<class Layers>
    void prepare(const Layers& layers,muxrt::ProgramMemory& pool) {
#ifdef MUXRT_DENSE_NVFP4
        if (layers.front().q.fp4.codes) {
            int device,major;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
            require(major>=10,"native NVFP4 requires Blackwell or later");
            return fp4.prepare(pool.take(fp4.workspace_bytes,"NVFP4 GEMM workspace"));
        }
#endif
        // Each pair shares one GEMM without copying or repacking the weights.
        for (const auto& b:layers) {
            require(b.q.bf16+4096*2560==b.k.bf16 && b.k.bf16+1024*2560==b.v.bf16 &&
                    b.gate.bf16+9728*2560==b.up.bf16,"expected adjacent QKV and gate/up weights");
        }
        gemm.prepare(pool.take(muxrt::cuda::Bf16Gemm::workspace_bytes,"BF16 GEMM workspace"));
    }

    template<class Layer>
    void run(const Layer& b, bool first, bool contiguous, unsigned n, float eps, float theta,
             const muxrt::cuda::Position* positions, const uint32_t* pages, float* x,
             float* normalized, float* q, float* k, float* v, float* attention,
             float* gate, float* up, B* scratch) {
        constexpr unsigned h=2560, qd=4096, kd=1024, inner=9728;
        // The up buffer holds two BF16 matrices or a single FP32 decode tile.
        auto out=reinterpret_cast<B*>(up);
        auto project=[&](const auto& weight,const auto* input,unsigned rows,unsigned columns) {
#ifdef MUXRT_DENSE_NVFP4
            if (weight.fp4.codes)
                return fp4.product(weight.fp4,input,out,rows,columns,n,reinterpret_cast<unsigned char*>(scratch));
#endif
            if constexpr (std::is_same_v<decltype(input),const B*>) {
                gemm.product(weight.bf16,input,out,rows,columns,n);
                return;
            } else {
                split<false,false><<<n*columns/256,256>>>(input,scratch,n*columns,n*columns);
                gemm.product(weight.bf16,scratch,out,rows,columns,n);
            }
        };
        if (n>scalar_limit || !b.q.bf16) {
            if (first) post_rms<<<n,256>>>(x,b.input,normalized,eps);
            else grouped_rms<<<n,512>>>(x,b.input,normalized,eps);
            project(b.q,normalized,qd+2*kd,h);
            scatter_qkv<<<dim3(n,(qd+2*kd)/256),256>>>(out,q,k,v,qd,kd);
        } else {
            short_rms<10,false,true><<<n,256>>>(x,b.input,normalized,eps);
            tiles<true,false,true>({b.q.to(q,qd),b.k.to(k,kd),b.v.to(v,kd)},normalized,h,n,false);
        }
        rotate<<<dim3(n,40),128>>>(q,k,b.q_norm,b.k_norm,positions,32,eps,theta);
        if (n==1) {
            // Projection scratch is idle between QKV scatter and output packing.
            constexpr size_t elements=Shape::context*Shape::sessions*qd*sizeof(B)/sizeof(float);
            static_assert(elements>=muxrt::cuda::split_elements(8));
            check(muxrt::cuda::bf16_split_decode(positions,pages,q,k,v,static_cast<B*>(b.keys),
                  static_cast<B*>(b.values),attention,8,Shape::context,reinterpret_cast<float*>(scratch),elements));
        } else check(muxrt::cuda::bf16_turn(positions,pages,q,k,v,static_cast<B*>(b.keys),
              static_cast<B*>(b.values),attention,n,32,8,contiguous));
        if (n>scalar_limit || !b.q.bf16) {
            project(b.o,attention,h,qd);
            combine<<<n*h/256,256>>>(out,x,false,n*h);
            post_rms<<<n,256>>>(x,b.post,normalized,eps);
            project(b.gate,normalized,2*inner,h);
#ifdef MUXRT_DENSE_NVFP4
            if (b.down.fp4.codes) {
                // Packing consumes both halves of out before GEMM overwrites it.
                fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));
            } else
#endif
            {
                auto middle=reinterpret_cast<B*>(gate);
                activate<<<dim3(n,inner/256),256>>>(out,middle,inner);
                project(b.down,middle,h,inner);
            }
            combine<<<n*h/256,256>>>(out,x,true,n*h);
        } else {
            tiles<true,false,true>({b.o.to(x,h),{},{}},attention,qd,n,true);
            short_rms<10,false,true><<<n,256>>>(x,b.post,normalized,eps);
            tiles<true,false,true>({b.gate.to(gate,inner),b.up.to(up,inner),{}},normalized,h,n,false);
            activate_scalar<<<n*inner/256,256>>>(gate,up);
            tiles<true,false,true>({b.down.to(x,h),{},{}},gate,inner,n,true,true);
        }
        check(cudaGetLastError());
    }
};
} // namespace dense::window
