// Stateless BF16 primitives. A causal attention call accepts either complete
// matrices or the same token-major history directory used by prefix matmuls.
#pragma once
namespace graph {
__device__ unsigned pair_bits(B a,B b) {
    return unsigned(__bfloat16_as_ushort(a)) | (unsigned(__bfloat16_as_ushort(b))<<16);
}

__device__ float warp_sum(float x) {
    for (int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

// Transform one disjoint 16-feature panel in place at load time.
// Each lane then reads a complete MMA A fragment with one aligned load.
__global__ void pack_projection(uint4* w,int inputs) {
    extern __shared__ uint4 packed_panel[];
    auto panel=reinterpret_cast<const unsigned*>(packed_panel);
    auto dst=w+blockIdx.x*(2*inputs);
    for (int i=threadIdx.x;i<2*inputs;i+=blockDim.x)
        packed_panel[i]=dst[i];
    __syncthreads();
    for (int i=threadIdx.x;i<2*inputs;i+=blockDim.x) {
        int lane=i%32, j=(lane/4)*(inputs/2)+(i/32)*8+lane%4;
        dst[i]=make_uint4(panel[j],panel[4*inputs+j],panel[j+4],panel[4*inputs+j+4]);
    }
}

template<bool Packed>
__device__ inline muxrt::cuda::bf16_detail::A fragment(const B* w,int panel,int inputs,int j) {
    if constexpr (Packed) {
        auto a=reinterpret_cast<const uint4*>(w)[panel*(2*inputs)+(j/8)*32+threadIdx.x];
        return {{a.x,a.y,a.z,a.w}};
    } else {
        auto t=reinterpret_cast<const unsigned*>(w+(panel*16+threadIdx.x/4)*inputs)+j;
        return {{t[0],t[4*inputs],t[4],t[4*inputs+4]}};
    }
}

// A warp projects up to eight input rows onto sixteen output features.
// Use the same FP32 accumulation order for prefill tails and single-row decode.
template<int Tiles,bool Packed>
__global__ void tiled_projection(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    using namespace muxrt::cuda::bf16_detail;
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    int col=blockIdx.x*16+group, row=blockIdx.y*8+group;
    auto activation=reinterpret_cast<const unsigned*>(x+(row<rows ? row : 0)*inputs);
    F sum{};
    // Issue independent loads ahead of the serial MMA chain. Keep
    // reduction order fixed regardless of the chosen load group.
    for (int base=0;base<inputs/2;base+=Tiles*8) {
        #pragma unroll
        for (int tile=0;tile<Tiles;++tile) {
            int j=base+tile*8+pair;
            A a=fragment<Packed>(w,blockIdx.x,inputs,j);
            R b{{activation[j],activation[j+4]}};
            dot(sum,a,b);
        }
    }
    for (int i=0;i<2;++i) {
        int r=blockIdx.y*8+pair*2+i;
        if (r<rows) {
            y[r*outputs+col]=B(sum.x[i]);
            y[r*outputs+col+8]=B(sum.x[i+2]);
        }
    }
}

// Reuse each weight fragment across four groups of eight prompt rows,
// and each activation fragment across two groups of sixteen output features.
// Each accumulator follows tiled_projection's original K order.
template<bool Packed>
__global__ void block_projection(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    using namespace muxrt::cuda::bf16_detail;
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    int col=blockIdx.x*32+group, row=blockIdx.y*32;
    const unsigned* activation[4];
    #pragma unroll
    for (int r=0;r<4;++r) {
        int i=row+8*r+group;
        activation[r]=reinterpret_cast<const unsigned*>(x+(i<rows ? i : 0)*inputs);
    }
    F sum[2][4]{};
    #pragma unroll 2
    for (int j=pair;j<inputs/2;j+=8) {
        R b[4];
        #pragma unroll
        for (int r=0;r<4;++r) b[r]={{activation[r][j],activation[r][j+4]}};
        #pragma unroll
        for (int c=0;c<2;++c) {
            A a=fragment<Packed>(w,blockIdx.x*2+c,inputs,j);
            #pragma unroll
            for (int r=0;r<4;++r) dot(sum[c][r],a,b[r]);
        }
    }
    #pragma unroll
    for (int r=0;r<4;++r) {
        #pragma unroll
        for (int i=0;i<2;++i) {
            int dest=row+8*r+pair*2+i;
            if (dest>=rows) continue;
            #pragma unroll
            for (int c=0;c<2;++c) {
                auto out=y+dest*outputs+col+c*16;
                out[0]=B(sum[c][r].x[i]);
                out[8]=B(sum[c][r].x[i+2]);
            }
        }
    }
}

template<bool Packed>
static void launch_projection(const B* a,const B* w,B* out,int k,int n,int rows) {
    if (rows>=32 && n%32==0 && (rows+31)/32*(n/32)>=256) {
        block_projection<Packed><<<dim3(n/32,(rows+31)/32),32>>>(a,w,out,k,n,rows);
        return;
    }
    dim3 grid(n/16,(rows+7)/8);
    if (k%192==0 && rows==1) tiled_projection<12,Packed><<<grid,32>>>(a,w,out,k,n,rows);
    else if (k%128==0) tiled_projection<8,Packed><<<grid,32>>>(a,w,out,k,n,rows);
    else if (k%64==0) tiled_projection<4,Packed><<<grid,32>>>(a,w,out,k,n,rows);
    else tiled_projection<1,Packed><<<grid,32>>>(a,w,out,k,n,rows);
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

// Load the input and scale before the reduction, then reuse both
// from registers. Two 32-lane groups and four elements per lane give
// the same reduction tree as the arbitrary-width fallback.
template<int Blocks>
__global__ void short_rms(const B* x,const B* scale,B* y,int n,float eps) {
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    ushort4 data[2*Blocks]{}, weight[2*Blocks]{};
    #pragma unroll
    for (int t=0;t<2*Blocks;++t) {
        int i=t*32+threadIdx.x;
        if (i<n/4) {
            data[t]=reinterpret_cast<const ushort4*>(x)[i];
            weight[t]=reinterpret_cast<const ushort4*>(scale)[i];
        }
    }
    float sum=0;
    #pragma unroll
    for (int g=0;g<2;++g) {
        float partial[4]{};
        #pragma unroll
        for (int t=g;t<2*Blocks;t+=2) {
            auto v=data[t];
            unsigned short bits[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int j=0;j<4;++j) {
                float f=float(__ushort_as_bfloat16(bits[j]));
                partial[j]=fmaf(f,f,partial[j]);
            }
        }
        sum+=partial[0]+partial[1]+partial[2]+partial[3];
    }
    float inv=rsqrtf(__fmul_rn(warp_sum(sum),1.f/n)+eps);
    #pragma unroll
    for (int t=0;t<2*Blocks;++t) {
        int i=t*32+threadIdx.x;
        if (i<n/4) {
            auto v=data[t],w=weight[t];
            auto apply=[inv](unsigned short a,unsigned short b) {
                return __bfloat16_as_ushort(B(float(B(float(__ushort_as_bfloat16(a))*inv))*float(__ushort_as_bfloat16(b))));
            };
            reinterpret_cast<ushort4*>(y)[i]=make_ushort4(apply(v.x,w.x),apply(v.y,w.y),apply(v.z,w.z),apply(v.w,w.w));
        }
    }
}

__global__ void rms(const B* x,const B* scale,B* y,int n,float eps) {
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    float sum=0;
    // Four independent sums per lane, with a fixed tree across all row counts.
    // Pair the two 32-lane groups before shuffling so that a row needs one warp.
    for (int group=0;group<2;++group) {
        float partial[4]{};
        for (int i=4*(threadIdx.x+32*group);i<n;i+=256) {
            #pragma unroll
            for (int j=0;j<4;++j) if (i+j<n) {
                float value=float(x[i+j]);
                partial[j]=fmaf(value,value,partial[j]);
            }
        }
        sum+=partial[0]+partial[1]+partial[2]+partial[3];
    }
    float inv=rsqrtf(__fmul_rn(warp_sum(sum),1.f/n)+eps);
    for (int i=threadIdx.x;i<n;i+=32) y[i]=B(float(B(float(x[i])*inv))*float(scale[i]));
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

// A 16x8 MMA can consume eight adjacent queries from the same head.
// The grouped path starts on an eight-row boundary so all queries end
// in the same 16-key tile. Only that tile needs per-query V masking.
template<int Queries>
__global__ void causal_attention(const B* q,Sequence k,Sequence v,B* out,
                                 int n,int kv,int width,int first,int stride) {
    extern __shared__ float scores[];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, length=first+(blockIdx.y+1)*Queries;
    int prefix=length-Queries;
    int head=blockIdx.x/(n/kv)*width;
    int base=blockIdx.y*Queries*n+blockIdx.x*width;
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
} // namespace graph
