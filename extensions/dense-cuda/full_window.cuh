#pragma once
#include <muxrt/bf16_gemm.cuh>
#include <muxrt/bf16_vector.cuh>
#include <muxrt/bf16_span.cuh>
#include <muxrt/bf16_split.cuh>
#include "ops.cuh"

// Qwen3-4B BF16 and NVFP4 plans. The shape guard in Checkpoint fixes all block widths.
// Keep the matrix reductions, RMS order and rotary rounding in one plan.
namespace dense::window {
__device__ inline float bf(float x) { return float(B(x)); }

#ifdef MUXRT_DENSE_NVFP4
// One warp merges a 128-channel head. Retain the BF16 boundary before
// E2M1 quantization and keep scale bytes after all rows of packed codes.
struct AttentionPack {
    static constexpr unsigned width=4;
    float global;
    __device__ void operator()(unsigned char* codes,unsigned i,const float (&v)[width]) const {
        float rounded[width];
        #pragma unroll
        for(unsigned j=0;j<width;++j) rounded[j]=bf(v[j]);
        const unsigned channels=gridDim.x*128;
        muxrt::cuda::nvfp4::store<width>(codes,codes+gridDim.y*channels/2,global,i,channels/16,rounded);
    }
};

template<unsigned Width>
__device__ inline void pack_norm(B* storage,const B (&rounded)[Width],unsigned column,float global) {
    auto codes=reinterpret_cast<unsigned char*>(storage);
    float values[Width];
    #pragma unroll
    for(unsigned i=0;i<Width;++i) values[i]=float(rounded[i]);
    muxrt::cuda::nvfp4::store<Width>(codes,codes+gridDim.x*1280,global,
                                   (blockIdx.x*2560+column)/Width,160,values);
}
#endif

// Reduce eight adjacent elements per lane. Explicitly round the squares
// before addition for the input norm following an MLP residual.

template<bool Add=false,bool Pack=false>
__global__ void grouped_rms(float* x,Matrix weight,B* y,float eps,const B* add=nullptr,float global=0.f) {
    unsigned lane=threadIdx.x;
    unsigned d=lane*8;
    unsigned offset=blockIdx.x*2560+d;
    float v[8]={};
    if (d<2560) {
        const auto src=reinterpret_cast<const float4*>(x+offset);
        float4 lo=src[0], hi=src[1];
        memcpy(v,&lo,16);
        memcpy(v+4,&hi,16);
        if constexpr(Add) {
            B residual[8];
            uint4 word=*reinterpret_cast<const uint4*>(add+offset);
            memcpy(residual,&word,16);
            #pragma unroll
            for(int i=0;i<8;++i) v[i]+=float(residual[i]);
            memcpy(&lo,v,16);
            memcpy(&hi,v+4,16);
            auto dest=reinterpret_cast<float4*>(x+offset);
            dest[0]=lo;
            dest[1]=hi;
        }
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
        B weights[8], values[8];
        uint4 packed=*reinterpret_cast<const uint4*>(weight+d);
        memcpy(weights,&packed,16);
        #pragma unroll
        for (int i=0;i<8;++i) values[i]=B(v[i]*scale*float(weights[i]));
#ifdef MUXRT_DENSE_NVFP4
        if constexpr(Pack) return pack_norm(y,values,d,global);
#endif
        memcpy(&packed,values,16);
        *reinterpret_cast<uint4*>(y+offset)=packed;
    }
}

// The embedding and post-attention residual use three 1024-wide stripes.
template<bool Add=false,bool Pack=false>
__global__ void post_rms(float* x,Matrix weight,B* y,float eps,const B* add=nullptr,float global=0.f) {
    const unsigned d=threadIdx.x*4;
    x+=blockIdx.x*2560;
    if constexpr(!Pack) y+=blockIdx.x*2560;
    if constexpr (Add) add+=blockIdx.x*2560;
    float vals[3][4]={};
    #pragma unroll
    for(int j=0;j<3;++j) {
        unsigned t=j*1024+d;
        if(t>=2560) continue;
        float4 chunk=*reinterpret_cast<const float4*>(x+t);
        memcpy(vals[j],&chunk,16);
        if constexpr (Add) {
            uint2 word=*reinterpret_cast<const uint2*>(add+t);
            B inc[4];
            memcpy(inc,&word,8);
            #pragma unroll
            for(int i=0;i<4;++i) vals[j][i]=bf(vals[j][i])+float(inc[i]);
            memcpy(&chunk,vals[j],16);
            *reinterpret_cast<float4*>(x+t)=chunk;
        }
    }
    float a[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float first=vals[0][i],second=vals[1][i];
        float sum=__fmaf_rn(first,first,__fmul_rn(second,second));
        if(d<512) {
            float last=vals[2][i];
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
    for (int j=0;j<3;++j) {
        unsigned t=j*1024+d;
        if (t>=2560) continue;
        uint2 word=*reinterpret_cast<const uint2*>(weight+t);
        B w[4],result[4];
        memcpy(w,&word,8);
        #pragma unroll
        for(int i=0;i<4;++i) result[i]=B(vals[j][i]*scale*float(w[i]));
#ifdef MUXRT_DENSE_NVFP4
        if constexpr(Pack) {
            pack_norm(y,result,t,global);
            continue;
        }
#endif
        memcpy(&word,result,8);
        *reinterpret_cast<uint2*>(y+t)=word;
    }
}
// Prefill appends values directly into paged storage, leaving the V
// staging area available for a per-turn table shared by all layers.
__global__ void coefficients(const muxrt::cuda::Position* pos,float theta,float2* table) {
    unsigned d=threadIdx.x;
    float s,c;
    sincosf(pos[blockIdx.x].index*(1.f/powf(theta,float(d)/64)),&s,&c);
    table[blockIdx.x*64+d]=make_float2(bf(c),bf(s));
}

// Four contiguous 32-channel stripes per warp. The two rows of
// rotary coefficients also cover the two halves of each KV vector.
template<bool Append>
__global__ void rotate(const B* in, float* q, float* k, float* v, Matrix q_norm, Matrix k_norm,
                       const muxrt::cuda::Position* pos, float eps, float theta,
                       const uint32_t* pages,B* keys,B* values) {
    const unsigned d=threadIdx.x, head=blockIdx.y*4+threadIdx.y, row=blockIdx.x;
    const bool query=head<32;
    const unsigned offset=row*(query ? 4096 : 1024)+(head%32)*128;
    Matrix weight=query ? q_norm : k_norm;
    const auto src=in+row*6144+head*128+d;
    float data[4], squares[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        data[i]=float(src[i*32]);
        float t=data[i]*data[i];
        #pragma unroll
        for(int step : {2,4,1}) t+=__shfl_xor_sync(0xffffffff,t,step);
        squares[i]=t;
    }
    float total=(squares[0]+squares[2])+(squares[1]+squares[3]);
    total+=__shfl_xor_sync(0xffffffff,total,16);
    total+=__shfl_xor_sync(0xffffffff,total,8);
    const float scale=rsqrtf(total/128.f+eps);
    #pragma unroll
    for(int i=0;i<4;++i) data[i]=data[i]*scale*float(weight[d+i*32]);
    const auto position=pos[row];
    size_t slot=0;
    if constexpr (Append) {
        if (!query) slot=((size_t(pages[position.table+position.index/16])*16+position.index%16)
                         *8+head-32)*128+d;
    }
    #pragma unroll
    for(int i=0;i<2;++i) {
        unsigned j=d+i*32;
        float s,c;
        if constexpr (Append) {
            float2 coeff=reinterpret_cast<const float2*>(v)[row*64+j];
            c=coeff.x;
            s=coeff.y;
        } else {
            sincosf(position.index*(1.f/powf(theta,float(j)/64)),&s,&c);
            c=bf(c); s=bf(s);
        }
        const float a=data[i],b=data[i+2];
        float lo=__fmaf_rn(c,a,-__fmul_rn(s,b)),hi=__fmaf_rn(c,b,__fmul_rn(s,a));
        if (query) {
            if constexpr (Append) {
                auto* packed=reinterpret_cast<B*>(q);
                packed[offset+j]=B(lo);
                packed[offset+j+64]=B(hi);
            } else {
                q[offset+j]=bf(lo);
                q[offset+j+64]=bf(hi);
            }
        } else if constexpr (Append) {
            keys[slot+i*32]=B(lo);
            keys[slot+i*32+64]=B(hi);
            values[slot+i*32]=src[1024+i*32];
            values[slot+i*32+64]=src[1024+i*32+64];
        } else {
            k[offset+j]=bf(lo);
            k[offset+j+64]=bf(hi);
            v[offset+j]=float(src[1024+i*32]);
            v[offset+j+64]=float(src[1024+i*32+64]);
        }
    }
}

__global__ void combine(const B* y,float* residual,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) residual[i]+=__bfloat162float(y[i]);
}

__global__ void activate(const B* in,B* out,unsigned width) {
    unsigned col=blockIdx.y*256+threadIdx.x;
    unsigned row=blockIdx.x;
    auto src=in+row*2*width+col;
    float a=__bfloat162float(src[0]);
    out[row*width+col]=__float2bfloat16(__fdividef(a,1.f+expf(-a))*__bfloat162float(src[width]));
}


template<unsigned Inner>
__global__ void packed_activate(const uint4* input,uint4* output) {
    static_assert(Inner%512==0);
    constexpr unsigned width=Inner/8;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned src=(i/width)*width+i;
    uint4 a=input[src],b=input[src+width];
    B gate[8],up[8];
    memcpy(gate,&a,16);memcpy(up,&b,16);
    #pragma unroll
    for(int j=0;j<8;++j) {
        float v=float(gate[j]);
        gate[j]=B(__fdividef(v,1.f+expf(-v))*float(up[j]));
    }
    memcpy(&a,gate,16);
    output[i]=a;
}

// Compare the projected prefix against the same rows of a full GEMM.
__global__ void compare_projection(const B* full,const B* reduced,unsigned* changed) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (__bfloat16_as_ushort(full[i])!=__bfloat16_as_ushort(reduced[i]))
        atomicExch(changed,1u);
}

__global__ void select_ends(const float* x,float* residual,unsigned boundary,unsigned n) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned row=blockIdx.y;
    const unsigned src=(row || !boundary ? n : boundary)-1;
    residual[row*2560+i]=x[src*2560+i];
}

__global__ void finish_ends(const B* add,const float* residual,float* x,unsigned boundary,unsigned n) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned row=blockIdx.y;
    const unsigned dst=(row || !boundary ? n : boundary)-1;
    x[dst*2560+i]=residual[row*2560+i]+float(add[row*2560+i]);
}

class Plan {
    // cuBLAS may change the reduction order at small M. Compare each
    // shape on its first long prefill and retain the decision locally.
    enum class Tail : unsigned char { unknown, full, compact };
    Tail reductions[Shape::sessions][Shape::context*Shape::sessions+1]={};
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
    void run(const Layer& b, bool first, Matrix next, bool initialize, unsigned boundary, unsigned n, float eps, float theta,
             const muxrt::cuda::Position* positions, const uint32_t* pages, float* x,
             float* normalized, float* q, float* k, float* v, float* attention,
             float* gate, float* up, B* scratch) {
        constexpr unsigned h=2560, qd=4096, kd=1024, inner=9728;
        // Gate and up projections share the same BF16 output buffer.
        auto out=reinterpret_cast<B*>(up);
        const unsigned total=n, width=boundary ? 2 : 1;
        auto& policy=reductions[width-1][total];
        bool compact=!next && policy==Tail::compact;
#ifdef MUXRT_DENSE_NVFP4
        // The NVFP4 plan already excludes split-K reductions.
        if (!next && total>=128 && b.o.fp4.codes) compact=true;
#endif
        // A one-row BF16 product can select GEMV with a different reduction.
        // Use the same two-row GEMM for the comparison and terminal work.
        const unsigned tail_rows=b.o.bf16 ? 2 : width;
        const bool probe=first && total>=(boundary ? 288u : 512u) &&
                         policy==Tail::unknown && b.o.bf16;
        auto changed=reinterpret_cast<unsigned*>(k);
        auto project=[&](const auto& weight,const B* input,unsigned rows,unsigned columns,bool test=false) {
#ifdef MUXRT_DENSE_NVFP4
            if (weight.fp4.codes)
                return fp4.product(weight.fp4,input,out,rows,columns,n,reinterpret_cast<unsigned char*>(scratch));
#endif
            if (!compact && n==1 && columns==h) {
                muxrt::cuda::bf16_vector_product<h><<<rows/2,32>>>(weight.bf16,input,out);
                return;
            }
            if (!compact && n==1 && columns==qd) {
                muxrt::cuda::bf16_vector_product<qd><<<rows/2,32>>>(weight.bf16,input,out);
                return;
            }
            gemm.product(weight.bf16,input,out,rows,columns,n);
            if (test) {
                // Query storage is dead after attention and fits the largest probe.
                auto reduced=reinterpret_cast<B*>(q);
                gemm.product(weight.bf16,input,reduced,rows,columns,tail_rows);
                compare_projection<<<tail_rows*rows/256,256>>>(out,reduced,changed);
            }
        };
        // Each nonterminal layer leaves its residual in x and prepares the next
        // normalized input in scratch. A resumed turn owns only x, so it
        // must regenerate that input even in the middle of a prompt.
        auto norm=reinterpret_cast<B*>(normalized);

        // A short prompt still has causal dependencies between tokens.
        // Only one token per independent session is a decode step.
        const bool decode=n==width;
        const bool span=!decode;
#ifdef MUXRT_DENSE_NVFP4
        const bool fused=decode && b.q.fp4.codes;
        auto packed_input=[&](const auto& w,unsigned rows) {
#ifdef MUXRT_DENSE_FP4_TILES
            if (w.tiles) {
                namespace tile=muxrt::cuda::nvfp4::decode;
                auto launch=n==1 ? tile::product<h,1> : tile::product<h,2>;
                auto codes=reinterpret_cast<const unsigned*>(scratch);
                launch<<<rows/32,64>>>(w.tiles,codes,codes+n*h/8,w.fp4.alpha,out,rows);
                return;
            }
#endif
            fp4.packed_product(w.fp4,out,rows,h,n,reinterpret_cast<unsigned char*>(scratch));
        };
        if (fused) {
            if (first) post_rms<false,true><<<n,256>>>(x,b.input,scratch,eps,nullptr,b.q.fp4.global);
            else if (initialize) grouped_rms<false,true><<<n,512>>>(x,b.input,scratch,eps,nullptr,b.q.fp4.global);
            packed_input(b.q,qd+2*kd);
        } else
#endif
        {
            if (first) post_rms<<<n,256>>>(x,b.input,norm,eps);
            else if (initialize) grouped_rms<<<n,512>>>(x,b.input,norm,eps);
            project(b.q,norm,qd+2*kd,h);
        }
        if (span && initialize)
            coefficients<<<n,64>>>(positions,theta,reinterpret_cast<float2*>(v));
        auto rotary=span ? rotate<true> : rotate<false>;
        rotary<<<dim3(n,10),dim3(32,4)>>>(out,q,k,v,b.q_norm,b.k_norm,positions,eps,theta,
                                         pages,static_cast<B*>(b.keys),static_cast<B*>(b.values));
        if (decode) {
            // Projection scratch is idle between rotary embedding and output packing.
            constexpr size_t elements=Shape::context*Shape::sessions*qd*sizeof(B)/sizeof(float);
            static_assert(elements>=2*muxrt::cuda::split_elements(8));
            auto split=[&](auto dest,auto... store) {
                check(muxrt::cuda::bf16_split_decode(positions,pages,q,k,v,static_cast<B*>(b.keys),
                      static_cast<B*>(b.values),dest,8,Shape::context,reinterpret_cast<float*>(scratch),
                      elements,nullptr,n,store...));
            };
#ifdef MUXRT_DENSE_NVFP4
            if (fused) split(reinterpret_cast<unsigned char*>(attention),AttentionPack{b.o.fp4.global});
            else
#endif
                split(reinterpret_cast<B*>(attention));
        } else if (compact) {
            // All K/V rows were appended by rotate. The final layer only
            // needs the last query of each session. Preserve the 128-key
            // attention reduction even when issuing just one query.
            for (unsigned i=0;i<width;++i) {
                const unsigned last=(i || !boundary ? total : boundary)-1;
                check(muxrt::cuda::bf16_span_prefill(positions+last,pages,
                      reinterpret_cast<B*>(q)+last*qd,static_cast<B*>(b.keys),
                      static_cast<B*>(b.values),reinterpret_cast<B*>(attention)+i*qd,1,32,8));
            }
        } else {
            check(muxrt::cuda::bf16_span_prefill(positions,pages,reinterpret_cast<B*>(q),static_cast<B*>(b.keys),
                  static_cast<B*>(b.values),reinterpret_cast<B*>(attention),n,32,8,nullptr,boundary));
        }
        if (probe) check(cudaMemsetAsync(changed,0,sizeof(unsigned)));
        if (compact) {
            // A single prompt needs just one attention result. Give the
            // unused GEMM row defined inputs and commit only the real row.
            if (tail_rows>width)
                check(cudaMemsetAsync(reinterpret_cast<B*>(attention)+qd,0,qd*sizeof(B)));
            select_ends<<<dim3(h/256,tail_rows),256>>>(x,q,boundary,total);
            n=tail_rows;
        }
#ifdef MUXRT_DENSE_NVFP4
        if (fused) fp4.packed_product(b.o.fp4,out,h,qd,n,reinterpret_cast<unsigned char*>(attention));
        else
#endif
            project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);
#ifdef MUXRT_DENSE_NVFP4
        if (fused) {
            post_rms<true,true><<<n,256>>>(x,b.post,scratch,eps,out,b.gate.fp4.global);
            packed_input(b.gate,2*inner);
        } else
#endif
        {
            post_rms<true><<<n,256>>>(compact ? q : x,b.post,norm,eps,out);
            if (decode && b.pair_gate) {
                auto gate_product=n==1 ? muxrt::cuda::bf16_pair::vector_product<h,2*inner>
                                       : muxrt::cuda::bf16_pair::product<h,2*inner>;
                gate_product<<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out);
            } else if (b.pair_gate && !compact && n<=16) {
                // Larger cuBLAS shapes can change reduction order. Keep
                // terminal probes and their compact replays on the same GEMM.
                auto short_gate=n<=8 ? muxrt::cuda::bf16_pair::span_product<h,2*inner,1>
                                     : muxrt::cuda::bf16_pair::span_product<h,2*inner,2>;
                short_gate<<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out,n);
            } else project(b.gate,norm,2*inner,h,probe);
        }
#ifdef MUXRT_DENSE_NVFP4
        if (b.down.fp4.codes) {
            // Packing consumes both halves of out before GEMM overwrites it.
            fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));
        } else
#endif
        {
            auto middle=reinterpret_cast<B*>(gate);
            if (span && !compact) packed_activate<inner><<<n*(inner/512),64>>>(
                reinterpret_cast<const uint4*>(out),reinterpret_cast<uint4*>(middle));
            else activate<<<dim3(n,inner/256),256>>>(out,middle,inner);
            project(b.down,middle,h,inner,probe);
        }
        if (probe) {
            unsigned mismatch;
            check(cudaMemcpy(&mismatch,changed,sizeof(mismatch),cudaMemcpyDeviceToHost));
            policy=mismatch ? Tail::full : Tail::compact;
        }
        if (compact) finish_ends<<<dim3(h/256,width),256>>>(out,q,x,boundary,total);
#ifdef MUXRT_DENSE_NVFP4
        else if (fused && next)
            grouped_rms<true,true><<<n,512>>>(x,next,scratch,eps,out,(&b+1)->q.fp4.global);
#endif
        else if (next) grouped_rms<true><<<n,512>>>(x,next,norm,eps,out);
        else combine<<<n*h/256,256>>>(out,x,n*h);
        check(cudaGetLastError());
    }
};
} // namespace dense::window
