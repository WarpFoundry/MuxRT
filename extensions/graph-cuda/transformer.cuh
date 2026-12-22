// Stateless BF16 primitives. A causal attention call accepts either complete
// matrices or the same token-major history directory used by prefix matmuls.
#pragma once
#include <cuda_pipeline.h>
namespace graph {
__device__ unsigned pair_bits(B a,B b) {
    return unsigned(__bfloat16_as_ushort(a)) | (unsigned(__bfloat16_as_ushort(b))<<16);
}

__device__ float warp_sum(float x) {
    for (int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

__global__ void projection(const B* x,const B* w,B* y,int inputs,int outputs) {
    int col=blockIdx.x*blockDim.y+threadIdx.y;
    if (col>=outputs) return;
    x+=blockIdx.y*inputs;
    w+=col*inputs;
    float v=0;
    for (int j=threadIdx.x;j<inputs;j+=32) v=fmaf(float(x[j]),float(w[j]),v);
    v=warp_sum(v);
    if (!threadIdx.x) y[blockIdx.y*outputs+col]=B(v);
}

__device__ inline B rotated(B value,float other,B cosine,B sine) {
    return B(float(B(float(value)*float(cosine)))+float(B(other*float(sine))));
}

// One warp per normalization group. Keep four consecutive channels per
// lane as in rms_rows, then exchange the two halves without a global store.
template<int Width>
__device__ __forceinline__ void rms_rotary_block(const B* x,const B* scale,const B* c,const B* s,B* y,int heads,float eps) {
    static_assert(Width==64 || Width==128);
    using namespace muxrt::cuda::bf16_detail;
    int channel=4*threadIdx.x;
    int i=blockIdx.x*Width+channel, t=(blockIdx.x/heads)*Width+channel;
    B data[4];
    float sum=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        data[j]=channel<Width ? x[i+j] : B(0.f);
        float v=float(data[j]);
        sum=fmaf(v,v,sum);
    }
    float inv=rms_inverse(sum,Width,eps);
    #pragma unroll
    for (int j=0;j<4;++j) {
        B value=channel<Width ? rms_scaled(data[j],scale[channel+j],inv) : B(0.f);
        float other=__shfl_xor_sync(0xffffffff,float(value),Width/8);
        if (channel<Width)
            y[i+j]=rotated(value,channel<Width/2 ? -other : other,c[t+j],s[t+j]);
    }
}

__device__ __forceinline__ void rotate_block(const B* x,const B* c,const B* s,B* y,int width,int head,int n,int elements) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    int channel=i%head;
    if (channel>=width) { y[i]=x[i]; return; }
    int t=(i/n)*width+channel;
    float other=channel<width/2 ? -float(x[i+width/2]) : float(x[i-width/2]);
    y[i]=rotated(x[i],other,c[t],s[t]);
}

template<int Width>
__global__ void rms_rotary(const B* x,const B* scale,const B* c,const B* s,B* y,int heads,float eps) {
    rms_rotary_block<Width>(x,scale,c,s,y,heads,eps);
}

__global__ void rotate(const B* x,const B* c,const B* s,B* y,int width,int head,int n,int elements) {
    rotate_block(x,c,s,y,width,head,n,elements);
}

__device__ muxrt::cuda::bf16_detail::A value_tile(const B* page,int kv,int pair,int valid) {
    muxrt::cuda::bf16_detail::A data{};
    #pragma unroll
    for (int half=0;half<2;++half) {
        int j=pair*2+half*8;
        if (j<valid) {
            auto* a=page+j*kv;
            auto* b=j+1<valid ? a+kv : a;
            data.x[2*half]=pair_bits(a[0],b[0]);
            data.x[2*half+1]=pair_bits(a[8],b[8]);
        }
    }
    return data;
}

__device__ muxrt::cuda::bf16_detail::R prob_tile(const float* p,int pair,int valid) {
    muxrt::cuda::bf16_detail::R prob{};
    #pragma unroll
    for (int half=0;half<2;++half) {
        int j=pair*2+half*8;
        if (j<valid) prob.x[half]=pair_bits(B(p[j]),B(j+1<valid ? p[j+1] : 0.f));
    }
    return prob;
}

// Stage one 64-feature value head while computing QK. A padded row keeps
// 16-byte loads aligned and shifts successive rows across shared banks.
struct ValueStage {
    static constexpr int features=64, pitch=features+8, threads=512;
    static constexpr int parallel_from=192;
    static constexpr int bytes(int rows) {
        return ((rows+4)&~3)*sizeof(float)+rows*pitch*sizeof(B);
    }
};

// A 16x8 MMA can consume eight adjacent queries from the same head.
// The grouped path starts on an eight-row boundary so all queries end
// in the same 16-key tile. Only that tile needs per-query V masking.
template<int Queries,int FixedWidth=0,int Workers=0,int DirectWidth=0,bool Sdpa=false>
__device__ __forceinline__ void attention_block(const B* q,TokenRows<B> k,TokenRows<B> v,B* out,
                                 int n,int kv,int width,int first,int stride) {
    static_assert(FixedWidth==0 || FixedWidth==64 || FixedWidth==128);
    constexpr bool Stage=Queries==1 && FixedWidth!=0;
    static_assert(!Sdpa || (!Stage && !DirectWidth));
    static_assert(!Workers || (Stage && Workers==ValueStage::threads));
    static_assert(!DirectWidth || (Queries==1 && !FixedWidth && DirectWidth==64));
    if constexpr (DirectWidth) width=DirectWidth;
    if constexpr (Queries==8 && FixedWidth) width=FixedWidth;
    extern __shared__ __align__(16) float scores[];
    __shared__ float denominator[Queries];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, length=first+(blockIdx.y+1)*Queries;
    int prefix=length-Queries;
    int head=blockIdx.x/(n/kv)*width;
    int base=blockIdx.y*Queries*n+blockIdx.x*width;
    auto* staged=reinterpret_cast<B*>(scores+((stride+4)&~3));
    if constexpr (Stage) {
        static_assert(Queries==1);
        // Each z slice computes the entire score row but consumes only
        // its own 64 value columns. MMA accumulation order stays fixed.
        width=FixedWidth;
        // Issue independent page lookups before waiting on the value loads.
        constexpr int copies=Workers ? 8 : 1;
        #pragma unroll copies
        for (int index=threadIdx.x;index<length*8;index+=ValueStage::threads) {
            int row=index/8, col=index%8*8;
            auto src=v.row(row,kv)+head+blockIdx.z*ValueStage::features+col;
            __pipeline_memcpy_async(staged+row*ValueStage::pitch+col,src,16);
        }
        __pipeline_commit();
    }
    auto scaled=[width](float dot) {
        float scale=rsqrtf(float(width));
        if constexpr (Sdpa) return dot*scale;
        return float(B(float(B(dot))*scale));
    };
    if (width%16==0) {
        using namespace muxrt::cuda::bf16_detail;
        int group=lane/4,pair=lane%4;
        auto query=reinterpret_cast<const unsigned*>(q+base+(Queries==1 ? 0 : group*n));
        for (int start=16*warp;start<length;start+=blockDim.x/2) {
            int i=start+group;
            // One directory lookup serves a complete 16-token tile.
            auto page=k.row(start,kv)+head;
            auto lo=reinterpret_cast<const unsigned*>(page+(i<length ? group*kv : 0));
            auto hi=reinterpret_cast<const unsigned*>(page+(i+8<length ? (group+8)*kv : 0));
            F acc{};
            for (int j=pair;j<width/2;j+=8) {
                A a{{lo[j],hi[j],lo[j+4],hi[j+4]}};
                R b{{query[j],query[j+4]}};
                dot(acc,a,b);
            }
            #pragma unroll
            for (int t=0;t<(Queries==1 ? 1 : 2);++t) {
                int r=pair*2+t;
                if (r>=Queries) continue;
                auto p=scores+r*stride;
                if (i<length) p[i]=scaled(acc.x[t]);
                if (i+8<length) p[i+8]=scaled(acc.x[t+2]);
            }
        }
    } else {
        for (int i=lane;i<length;i+=32) {
            auto* key=k.row(i,kv)+head;
            float dot=0;
            for (int j=0;j<width;++j) dot=fmaf(float(q[base+j]),float(key[j]),dot);
            scores[i]=scaled(dot);
        }
    }
    __syncthreads();
    // Reduce in the same order across prompt blocks and single-token calls.
    if constexpr (Workers) {
        // Keep the original lane-wise sum and shuffle tree. Parallelize
        // independent exponentials and divisions across the staging block.
        float& scalar=scores[stride];
        float value[2]{};
        #pragma unroll
        for (int j=0;j<2;++j) {
            int i=threadIdx.x+j*Workers;
            if (i<length) value[j]=scores[i];
        }
        if (!warp) {
            float peak=-INFINITY;
            for (int i=lane;i<length;i+=32) peak=fmaxf(peak,scores[i]);
            for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
            if (!lane) scalar=peak;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<2;++j) {
            int i=threadIdx.x+j*Workers;
            if (i<length) scores[i]=value[j]=expf(value[j]-scalar);
        }
        __syncthreads();
        if (!warp) {
            float sum=0;
            for (int i=lane;i<length;i+=32) sum+=scores[i];
            sum=warp_sum(sum);
            if (!lane) scalar=sum;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<2;++j) {
            int i=threadIdx.x+j*Workers;
            if (i<length) scores[i]=float(B(value[j]/scalar));
        }
    } else if constexpr (DirectWidth) {
        // A short row fits in four registers per lane. Preserve the serial
        // per-lane sum and shuffle tree, with one final write to shared memory.
        if (!warp) {
            float values[4]{}, peak=-INFINITY;
            #pragma unroll
            for (int j=0;j<4;++j) {
                int i=lane+j*32;
                if (i<length) peak=fmaxf(peak,values[j]=scores[i]);
            }
            for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
            float sum=0;
            #pragma unroll
            for (int j=0;j<4;++j)
                if (lane+j*32<length) sum+=values[j]=expf(values[j]-peak);
            sum=warp_sum(sum);
            #pragma unroll
            for (int j=0;j<4;++j)
                if (lane+j*32<length) scores[lane+j*32]=float(B(values[j]/sum));
        }
    } else if (warp<Queries) {
        int visible=prefix+warp+1;
        auto p=scores+warp*stride;
        float peak=-INFINITY;
        for (int i=lane;i<visible;i+=32) peak=fmaxf(peak,p[i]);
        for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
        float sum=0;
        for (int i=lane;i<visible;i+=32) {
            p[i]=expf(p[i]-peak);
            sum+=p[i];
        }
        sum=warp_sum(sum);
        // SDPA consumes unnormalized BF16 weights in the value product.
        // Keep the normalization sum in FP32 until after accumulation.
        if constexpr (Sdpa) {
            if (!lane) denominator[warp]=sum;
        } else {
            for (int i=lane;i<visible;i+=32) p[i]=float(B(p[i]/sum));
        }
    }
    if constexpr (Stage) {
        __pipeline_wait_prior(0);
        v={staged};
        base+=blockIdx.z*ValueStage::features;
        width=ValueStage::features;
        kv=ValueStage::pitch;
        head=0;
    }
    __syncthreads();
    auto finish=[&](float value,int row) {
        if constexpr (Sdpa) value/=denominator[row];
        return B(value);
    };
    if (width%16==0) {
        using namespace muxrt::cuda::bf16_detail;
        int group=lane/4,pair=lane%4;
        for (int start=warp*16;start<width;start+=blockDim.x/2) {
            F acc{};
            int row=Queries==1 ? 0 : group;
            auto p=scores+row*stride;
            // Complete tiles need no visibility checks. Let the compiler
            // issue independent directory and value loads ahead of the MMA.
            int shared=(prefix/16)*16;
            #pragma unroll 16
            for (int i=0;i<shared;i+=16) {
                auto page=v.row(i,kv)+head+start+group;
                if constexpr (Workers) {
                    // Four 8x8 submatrices transpose token-major shared V
                    // into the feature-major MMA fragment, in original K order.
                    A a;
                    auto src=staged+(i+lane%8+(lane/16)*8)*ValueStage::pitch+start+(lane/8%2)*8;
                    unsigned addr=__cvta_generic_to_shared(src);
                    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a.x[0]),"=r"(a.x[1]),"=r"(a.x[2]),"=r"(a.x[3]) : "r"(addr));
                    dot(acc,a,prob_tile(p+i,pair,16));
                } else dot(acc,value_tile(page,kv,pair,16),prob_tile(p+i,pair,16));
            }
            if constexpr (Queries==8) {
                auto page=v.row(shared,kv)+head+start+group;
                auto prob=prob_tile(p+shared,pair,prefix+row+1-shared);
                // Probabilities already mask future tokens. For finite V the
                // same tile can serve all eight columns in one MMA.
                auto values=value_tile(page,kv,pair,length-shared);
                bool finite=true;
                #pragma unroll
                for (int j=0;j<4;++j) {
                    unsigned exponent=values.x[j]&0x7f807f80u;
                    finite &= (exponent&0xffffu)!=0x7f80u && (exponent>>16)!=0x7f80u;
                }
                if (__all_sync(0xffffffff,finite)) {
                    dot(acc,values,prob);
                    #pragma unroll
                    for (int j=0;j<2;++j) {
                        int dst=base+(2*pair+j)*n+start+group;
                        out[dst]=finish(acc.x[j],2*pair+j);
                        out[dst+8]=finish(acc.x[j+2],2*pair+j);
                    }
                } else {
                    // Zero times NaN or infinity would leak a future value.
                    #pragma unroll
                    for (int r=0;r<8;++r) {
                        auto last=acc;
                        dot(last,value_tile(page,kv,pair,prefix+r+1-shared),prob);
                        if (pair==r/2) {
                            out[base+r*n+start+group]=finish(last.x[r%2],r);
                            out[base+r*n+start+group+8]=finish(last.x[r%2+2],r);
                        }
                    }
                }
            } else {
                auto page=v.row(shared,kv)+head+start+group;
                dot(acc,value_tile(page,kv,pair,length-shared),prob_tile(p+shared,pair,length-shared));
                if (!pair) {
                    out[base+start+group]=finish(acc.x[0],0);
                    out[base+start+group+8]=finish(acc.x[2],0);
                }
            }
        }
        return;
    }
    for (int j=lane;j<width;j+=32) {
        float result=0;
        for (int i=0;i<length;++i) {
            float weight=Sdpa ? float(B(scores[i])) : scores[i];
            result=fmaf(weight,float(v.row(i,kv)[head+j]),result);
        }
        out[base+j]=finish(result,0);
    }
}

template<int Queries,int FixedWidth=0,int Workers=0,bool Sdpa=false>
__global__ void causal_attention(const B* q,TokenRows<B> k,TokenRows<B> v,B* out,
                                 int n,int kv,int width,int first,int stride) {
    attention_block<Queries,FixedWidth,Workers,0,Sdpa>(q,k,v,out,n,kv,width,first,stride);
}

template<int Width>
__global__ void direct_attention(const B* q,TokenRows<B> k,TokenRows<B> v,B* out,
                                 int n,int kv,int width,int first,int stride) {
    attention_block<1,0,0,Width>(q,k,v,out,n,kv,width,first,stride);
}

static auto direct_kernel(int width,int end) {
    return width==64 && end<=128 ? direct_attention<64> : causal_attention<1>;
}

static int grouped_queries(int first,int rows,int width) {
    return width%16==0 && first%8==0 && first+rows<=1024 ? rows/8*8 : 0;
}

// One device per worker. Each block stages a 64-column slice. Splitting
// a wide head also exposes parallelism on short sequences.
template<int Width> static auto staged_kernel(int length) {
    return length>=ValueStage::parallel_from
        ? causal_attention<1,Width,ValueStage::threads> : causal_attention<1,Width>;
}

template<int Width> static bool stage_values(int length) {
    // At most 16 asynchronous copies per thread before the commit.
    constexpr int max_rows=ValueStage::threads*16/(ValueStage::features/8);
    if ((Width==64 && length<128) || length>max_rows) return false;
    static const int limit=[] {
        int device,capacity;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        int bytes=std::min(capacity,ValueStage::bytes(max_rows));
        if (bytes>48*1024)
            check(cudaFuncSetAttribute(staged_kernel<Width>(max_rows),cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        return bytes;
    }();
    return ValueStage::bytes(length)<=limit;
}

// A single request may use a staged value kernel. A zero warp count
// reserves that path for the original single-request dispatcher.
static int tail_warps(int width,int end,int single_rows=0) {
    if (single_rows==1 && ((width==64 && stage_values<64>(end)) ||
                           (width==128 && stage_values<128>(end)))) return 0;
    if (width%16 || (single_rows>4 && end<=16)) return 1;
    return std::min(8,std::max(width/16,(end+15)/16));
}
} // namespace graph
