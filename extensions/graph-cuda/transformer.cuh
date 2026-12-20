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

__global__ void rotate(const B* x,const B* c,const B* s,B* y,int width,int n,int elements) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    int channel=i%width, t=(i/n)*width+channel;
    float other=channel<width/2 ? -float(x[i+width/2]) : float(x[i-width/2]);
    y[i]=B(float(B(float(x[i])*float(c[t])))+float(B(other*float(s[t]))));
}

struct Sequence {
    const B* data;
    const B* const* pages;
    unsigned width;
    __device__ const B* row(int i,int stride) const {
        return pages ? pages[i/width]+(i%width)*stride : data+i*stride;
    }
};

static Sequence sequence(const Tensor& t,bool paged,unsigned end) {
    if (!paged) return {static_cast<const B*>(t.data()),nullptr,0};
    auto* h=t.history();
    require(h && h->size()==end && h->width()==16,"invalid grouped attention history");
    return {nullptr,static_cast<const B* const*>(h->directory()),h->width()};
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
    static constexpr int bytes(int rows) {
        return ((rows+3)&~3)*sizeof(float)+rows*pitch*sizeof(B);
    }
};

// A 16x8 MMA can consume eight adjacent queries from the same head.
// The grouped path starts on an eight-row boundary so all queries end
// in the same 16-key tile. Only that tile needs per-query V masking.
template<int Queries,bool Stage=false>
__global__ void causal_attention(const B* q,Sequence k,Sequence v,B* out,
                                 int n,int kv,int width,int first,int stride) {
    extern __shared__ __align__(16) float scores[];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, length=first+(blockIdx.y+1)*Queries;
    int prefix=length-Queries;
    int head=blockIdx.x/(n/kv)*width;
    int base=blockIdx.y*Queries*n+blockIdx.x*width;
    auto* staged=reinterpret_cast<B*>(scores+((stride+3)&~3));
    if constexpr (Stage) {
        static_assert(Queries==1);
        width=ValueStage::features;
        for (int index=threadIdx.x;index<length*8;index+=blockDim.x) {
            int row=index/8, col=index%8*8;
            __pipeline_memcpy_async(staged+row*ValueStage::pitch+col,v.row(row,kv)+head+col,16);
        }
        __pipeline_commit();
    }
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
                if (i<length) p[i]=float(B(float(B(acc.x[t]))*rsqrtf(float(width))));
                if (i+8<length) p[i+8]=float(B(float(B(acc.x[t+2]))*rsqrtf(float(width))));
            }
        }
    } else {
        for (int i=lane;i<length;i+=32) {
            auto* key=k.row(i,kv)+head;
            float dot=0;
            for (int j=0;j<width;++j) dot=fmaf(float(q[base+j]),float(key[j]),dot);
            scores[i]=float(B(float(B(dot))*rsqrtf(float(width))));
        }
    }
    __syncthreads();
    // Reduce in the same order across prompt blocks and single-token calls.
    if (warp<Queries) {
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
        for (int i=lane;i<visible;i+=32) p[i]=float(B(p[i]/sum));
    }
    if constexpr (Stage) {
        __pipeline_wait_prior(0);
        v={staged,nullptr,0};
        kv=ValueStage::pitch;
        head=0;
    }
    __syncthreads();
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
                dot(acc,value_tile(page,kv,pair,16),prob_tile(p+i,pair,16));
            }
            if constexpr (Queries==8) {
                // A future value can be infinite even with a zero probability.
                // Mask the data itself before the final MMA, one column at a time.
                auto page=v.row(shared,kv)+head+start+group;
                auto prob=prob_tile(p+shared,pair,prefix+row+1-shared);
                #pragma unroll
                for (int r=0;r<8;++r) {
                    auto last=acc;
                    dot(last,value_tile(page,kv,pair,prefix+r+1-shared),prob);
                    if (pair==r/2) {
                        out[base+r*n+start+group]=B(last.x[r%2]);
                        out[base+r*n+start+group+8]=B(last.x[r%2+2]);
                    }
                }
            } else {
                auto page=v.row(shared,kv)+head+start+group;
                dot(acc,value_tile(page,kv,pair,length-shared),prob_tile(p+shared,pair,length-shared));
                if (!pair) {
                    out[base+start+group]=B(acc.x[0]);
                    out[base+start+group+8]=B(acc.x[2]);
                }
            }
        }
        return;
    }
    for (int j=lane;j<width;j+=32) {
        float result=0;
        for (int i=0;i<length;++i) result=fmaf(scores[i],float(v.row(i,kv)[head+j]),result);
        out[base+j]=B(result);
    }
}

// One device per worker. Keep direct reads for short prompts, other head
// widths, or when the full value prefix cannot fit in one block.
static bool stage_values(int length) {
    // At most 16 asynchronous copies per thread before the commit.
    constexpr int max_rows=ValueStage::threads*16/(ValueStage::features/8);
    if (length<128 || length>max_rows) return false;
    static const int limit=[] {
        int device,capacity;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        int bytes=std::min(capacity,ValueStage::bytes(max_rows));
        if (bytes>48*1024)
            check(cudaFuncSetAttribute(causal_attention<1,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        return bytes;
    }();
    return ValueStage::bytes(length)<=limit;
}
} // namespace graph
