#pragma once
#include <stdint.h>
#include <cuda_bf16.h>
#include <mma.h>

namespace hybrid {
using B=__nv_bfloat16;
// Keep the exported FP32 mean and epsilon addition as distinct operations.
__device__ __forceinline__ float mean_square(float squares,int width) {
    return __fmul_rn(squares,1.f/float(width));
}
// One warp shares each weight fragment among up to 16 live rows. Invalid
// lanes read a live row and suppress stores, preserving the full K traversal.
__global__ void tail_product(const B* x,const B* w,B* y,int rows,int n,int k) {
    int lane=threadIdx.x, col=(blockIdx.x*blockDim.y+threadIdx.y)*8;
    if(col>=n) return;
    int row=blockIdx.y*16+lane/4;
    const B* lo=x+min(row,rows-1)*k;
    const B* hi=x+min(row+8,rows-1)*k;
    w+=size_t(min(col+lane/4,n-1))*k;
    float a=0,b=0,c=0,d=0;
    for(int i=(lane%4)*2;i<k;i+=16) {
        unsigned q=*reinterpret_cast<const unsigned*>(lo+i);
        unsigned r=*reinterpret_cast<const unsigned*>(lo+i+8);
        unsigned s=*reinterpret_cast<const unsigned*>(hi+i);
        unsigned t=*reinterpret_cast<const unsigned*>(hi+i+8);
        unsigned u=*reinterpret_cast<const unsigned*>(w+i);
        unsigned v=*reinterpret_cast<const unsigned*>(w+i+8);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
            : "r"(q),"r"(s),"r"(r),"r"(t),"r"(u),"r"(v));
    }
    col+=2*(lane%4);
    if(row<rows && col<n) {
        y+=row*n+col;
        y[0]=B(a); if(col+1<n) y[1]=B(b);
        if(row+8<rows) {
            y[8*n]=B(c); if(col+1<n) y[8*n+1]=B(d);
        }
    }
}
inline void matrix_tail(const B* x,const B* w,B* y,int rows,int n,int k) {
    tail_product<<<dim3((n+31)/32,(rows+15)/16),dim3(32,4)>>>(x,w,y,rows,n,k);
}
// Transpose independent 8x8 tiles. The permutation is its own inverse.
__device__ int tile_index(int i) {
    return (i&~63) | ((i&7)<<3) | ((i>>3)&7);
}
__device__ float sum(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ float sigmoid(float x) {return 1.f/(1.f+expf(-x));}

// Pass a bounded prompt as launch arguments instead of submitting a copy per ID.
struct TokenWindow { int ids[512]; };
struct DecodeInput { int token, position; };
__global__ void gather_one(const DecodeInput* step,const B* embedding,B* x,int width) {
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        x[i]=embedding[size_t(step->token)*width+i];
}
__global__ void append_kv(const DecodeInput* step,const B* pair,B* k,B* v,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) {
        size_t at=size_t(step->position)*width+i;
        k[at]=pair[i];
        v[at]=pair[width+i];
    }
}
__global__ void gather_ids(const int* tokens,const B* embedding,B* x,int width) {
    int t=blockIdx.x;
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        x[t*width+i]=embedding[size_t(tokens[t])*width+i];
}
__global__ void gather(TokenWindow tokens,const B* embedding,B* x,int width) {
    int t=blockIdx.x;
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        x[t*width+i]=embedding[size_t(tokens.ids[t])*width+i];
}

__global__ void matvec(const B* x,const B* w,B* y,int n,int k) {
    int col=blockIdx.x*4+threadIdx.y;
    if(col>=n) return;
    float acc=0;
    for(int i=threadIdx.x;i<k;i+=32)
        acc=fmaf(float(x[blockIdx.y*k+i]),float(w[size_t(col)*k+i]),acc);
    acc=sum(acc);
    if(!threadIdx.x) y[blockIdx.y*n+col]=B(acc);
}


inline bool stream_projection(int rows,int n,int k) {
    // Each CTA owns four complete output columns. Each warp advances
    // eight 32-element stripes without a masked read.
    return rows==1 && n%4==0 && k%256==0;
}
// Neighboring blocks project different rows against the same four columns.
// Reuse weight cache lines without combining the FP32 reductions.
template<bool Grouped=false>
__global__ void stream_row(const B* __restrict__ x,const B* __restrict__ w,B* y,int k) {
    int col=(Grouped ? blockIdx.y : blockIdx.x)*4+threadIdx.y;
    if constexpr(Grouped) {
        x+=blockIdx.x*k;
        y+=blockIdx.x*gridDim.y*4;
    }
    w+=size_t(col)*k;
    float acc=0;
    for(int i=threadIdx.x;i<k;i+=256) {
        B a[8],b[8];
        #pragma unroll
        for(int j=0;j<8;++j) {
            a[j]=x[i+j*32];
            b[j]=__ldcs(w+i+j*32);
        }
        #pragma unroll
        for(int j=0;j<8;++j)
            acc=fmaf(float(a[j]),float(b[j]),acc);
    }
    acc=sum(acc);
    if(!threadIdx.x) y[col]=B(acc);
}
// Complete 16-row tiles use ordinary row-major SafeTensors weights.
// Reuse each fragment across neighboring tiles without reordering the K reduction.
template<int Side>
__global__ void tiles(const B* x,const B* w,B* y,int n,int k) {
    using namespace nvcuda::wmma;
    int row=blockIdx.y*16*Side,col=blockIdx.x*16*Side;
    fragment<accumulator,16,16,16,float> c[Side][Side];
    for(auto& line:c) for(auto& cell:line) fill_fragment(cell,0.f);
    for(int i=0;i<k;i+=16) {
        fragment<matrix_a,16,16,16,B,row_major> a[Side];
        fragment<matrix_b,16,16,16,B,col_major> b[Side];
        for(int j=0;j<Side;++j) {
            load_matrix_sync(a[j],x+(row+j*16)*k+i,k);
            load_matrix_sync(b[j],w+size_t(col+j*16)*k+i,k);
        }
        for(int r=0;r<Side;++r) for(int s=0;s<Side;++s)
            mma_sync(c[r][s],a[r],b[s],c[r][s]);
    }
    __shared__ __align__(32) float out[256];
    for(int r=0;r<Side;++r) for(int s=0;s<Side;++s) {
        store_matrix_sync(out,c[r][s],16,mem_row_major);
        __syncwarp();
        for(int i=threadIdx.x;i<256;i+=32)
            y[(row+r*16+i/16)*n+col+s*16+i%16]=B(out[i]);
        __syncwarp();
    }
}
// A warp shares each weight across four rows and each input across two
// columns. Mask the final stores and reuse row zero for absent inputs.
// Each lane visits the same K indices in the same order as stream_row.
__global__ void stream_tile(const B* __restrict__ x,const B* __restrict__ w,B* y,int rows,int k) {
    const int n=gridDim.y*8, col=blockIdx.y*8+threadIdx.y*2;
    const int row=blockIdx.x*4;
    x+=row*k;
    w+=size_t(col)*k;
    float acc[4][2]={};
    for(int i=threadIdx.x;i<k;i+=128) {
        #pragma unroll
        for(int s=0;s<4;++s) {
            float a[4],b[2];
            #pragma unroll
            for(int r=0;r<4;++r) a[r]=float(x[(row+r<rows?r:0)*k+i+s*32]);
            #pragma unroll
            for(int c=0;c<2;++c) b[c]=float(__ldcs(w+c*k+i+s*32));
            #pragma unroll
            for(int r=0;r<4;++r) {
                #pragma unroll
                for(int c=0;c<2;++c) acc[r][c]=fmaf(a[r],b[c],acc[r][c]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r) {
        #pragma unroll
        for(int c=0;c<2;++c) {
            float v=sum(acc[r][c]);
            if(!threadIdx.x && row+r<rows) y[(row+r)*n+col+c]=B(v);
        }
    }
}
inline void linear(const B* x,const B* w,B* y,int rows,int n,int k,bool streaming=false) {
    int bulk=n%16 ? 0 : rows/16*16;
    int wide=n%32 ? 0 : bulk/32*32;
    if(wide) tiles<2><<<dim3(n/32,wide/32),32>>>(x,w,y,n,k);
    if(bulk>wide) tiles<1><<<dim3(n/16,(bulk-wide)/16),32>>>(x+wide*k,w,y+wide*n,n,k);
    int tail=rows-bulk;
    if(streaming && stream_projection(rows,n,k))
        stream_row<<<n/4,dim3(32,4)>>>(x,w,y,k);
    else if(streaming && tail>=6 && tail<16 && n>=1024 && n%8==0 && n/8<=65535 && k%256==0)
        stream_tile<<<dim3((tail+3)/4,n/8),dim3(32,4)>>>(x+bulk*k,w,y+bulk*n,tail,k);
    else if(streaming && tail>1 && n/4<=65535 && stream_projection(1,n,k))
        stream_row<true><<<dim3(tail,n/4),dim3(32,4)>>>(x+bulk*k,w,y+bulk*n,k);
    else if(tail)
        matvec<<<dim3((n+3)/4,tail),dim3(32,4)>>>(x+bulk*k,w,y+bulk*n,n,k);
}
__global__ void norm(const B* x,const B* w,B* y,int n,float eps) {
    x+=blockIdx.x*n; y+=blockIdx.x*n;
    float ss=0;
    for(int i=threadIdx.x;i<n;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(mean_square(sum(ss),n)+eps);
    for(int i=threadIdx.x;i<n;i+=32) y[i]=B(float(x[i])*inv*(1.f+float(w[i])));
}

// Every lane contributes up to eight terms. Pairwise reduction keeps the
// summation depth logarithmic, including across the eight warps.
template<int Items,bool Add=false>
__global__ void short_norm(B* x,const B* w,B* y,int n,float eps,const B* add=nullptr) {
    static_assert(Items==8);
    __shared__ float partial[8];
    int lane=threadIdx.x;
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    float values[Items]={},weights[Items]={},squares[Items]={};
    #pragma unroll
    for(int t=0;t<Items;++t) {
        int i=lane+t*256;
        if(i<n) {
            B item=x[i];
            if constexpr(Add) {
                item=B(float(item)+float(add[blockIdx.x*n+i]));
                x[i]=item;
            }
            values[t]=float(item);
            weights[t]=1.f+float(w[i]);
            squares[t]=values[t]*values[t];
        }
    }
    #pragma unroll
    for(int half=Items/2;half;half/=2)
        for(int j=0;j<half;++j) squares[j]+=squares[j+half];
    float ss=sum(squares[0]);
    if(lane%32==0) partial[lane/32]=ss;
    __syncthreads();
    ss=partial[lane%8];
    #pragma unroll
    for(int j=4;j;j/=2) ss+=__shfl_xor_sync(0xffffffff,ss,j);
    float inv=rsqrtf(mean_square(ss,n)+eps);
    #pragma unroll
    for(int t=0;t<Items;++t) {
        int i=lane+t*256;
        if(i<n) y[i]=B(values[t]*inv*weights[t]);
    }
}
// Each row contains adjacent gate and up vectors. The result must be
// disjoint from both inputs until every thread has read its row.
__global__ void packed_activation(const B* input,B* output,int channels,int elements) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*8;
    if(i>=elements) return;
    const B* source=input+i+(i/channels)*channels;
    B gate[8],up[8];
    uint4 g=*reinterpret_cast<const uint4*>(source);
    uint4 u=*reinterpret_cast<const uint4*>(source+channels);
    memcpy(gate,&g,sizeof(g));
    memcpy(up,&u,sizeof(u));
    #pragma unroll
    for(int j=0;j<8;j++) {
        float v=float(gate[j]);
        gate[j]=B(float(B(v*sigmoid(v)))*float(up[j]));
    }
    memcpy(&g,gate,sizeof(g));
    *reinterpret_cast<uint4*>(output+i)=g;
}

inline void normalize(B* x,const B* w,B* y,int n,float eps,int rows,int window=0) {
    // The short reduction uses a different FP32 summation tree.
    // Choose it once per logical window, but launch only the granted rows.
    const bool small=rows<=16 && window<=16;
    if(small && n<=2048)
        short_norm<8><<<rows,256>>>(x,w,y,n,eps);
    else norm<<<rows,32>>>(x,w,y,n,eps);
}
__global__ void combine(B* x,const B* b,int n,bool gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float a=float(x[i]);
    x[i]=B(gate ? float(B(a*sigmoid(a)))*float(b[i]) : a+float(b[i]));
}

// Fold the residual write into the ordered FP32 sum. Each lane still
// visits exactly the same BF16 inputs in the same order as norm().
__global__ void wide_residual(B* x,const B* add,const B* w,B* y,int n,float eps) {
    const int base=blockIdx.x*n;
    x+=base;add+=base;y+=base;
    float ss=0;
    for(int i=threadIdx.x;i<n;i+=256) {
        B v[8];
        #pragma unroll
        for(int j=0;j<8;++j)
            v[j]=B(float(x[i+j*32])+float(add[i+j*32]));
        #pragma unroll
        for(int j=0;j<8;++j) {
            x[i+j*32]=v[j];
            ss+=float(v[j])*float(v[j]);
        }
    }
    float inv=rsqrtf(mean_square(sum(ss),n)+eps);
    for(int i=threadIdx.x;i<n;i+=256) {
        #pragma unroll
        for(int j=0;j<8;++j) {
            int c=i+j*32;
            y[c]=B(float(x[c])*inv*(1.f+float(w[c])));
        }
    }
}
// Keep the BF16 residual visible to the next block and reduce its rounded
// values in the same order as a standalone norm.
// Stage a wide row once. All warps move aligned vectors, while warp zero
// keeps the original lane assignments and FP32 accumulation order.
template<int Capacity>
__global__ void staged_residual(B* x,const B* add,const B* w,B* y,int n,float eps) {
    __shared__ __align__(16) B values[Capacity];
    __shared__ float scale;
    const int base=blockIdx.x*n, lane=threadIdx.x;
    for(int i=lane*8;i<n;i+=blockDim.x*8) {
        uint4 a=*reinterpret_cast<const uint4*>(x+base+i);
        uint4 b=*reinterpret_cast<const uint4*>(add+base+i);
        B v[8],u[8];
        memcpy(v,&a,sizeof(a));
        memcpy(u,&b,sizeof(b));
        #pragma unroll
        for(int j=0;j<8;j++) v[j]=B(float(v[j])+float(u[j]));
        memcpy(&a,v,sizeof(a));
        *reinterpret_cast<uint4*>(x+base+i)=a;
        memcpy(values+i,&a,sizeof(a));
    }
    __syncthreads();
    if(lane<32) {
        float ss=0;
        #pragma unroll 8
        for(int i=lane;i<n;i+=32) ss+=float(values[i])*float(values[i]);
        float inv=rsqrtf(mean_square(sum(ss),n)+eps);
        if(!lane) scale=inv;
    }
    __syncthreads();
    for(int i=lane*8;i<n;i+=blockDim.x*8) {
        uint4 weight=*reinterpret_cast<const uint4*>(w+i);
        B v[8],u[8];
        memcpy(v,values+i,sizeof(weight));
        memcpy(u,&weight,sizeof(weight));
        #pragma unroll
        for(int j=0;j<8;j++) v[j]=B(float(v[j])*scale*(1.f+float(u[j])));
        memcpy(&weight,v,sizeof(weight));
        *reinterpret_cast<uint4*>(y+base+i)=weight;
    }
}
inline void residual_norm(B* x,const B* add,const B* w,B* y,int n,float eps,int rows) {
    if(n<=2048) short_norm<8,true><<<rows,256>>>(x,w,y,n,eps,add);
    else if(n%256==0 && n<=4096 && rows>=128 &&
            !((uintptr_t(x)|uintptr_t(add)|uintptr_t(w)|uintptr_t(y))&15))
        staged_residual<4096><<<rows,128>>>(x,add,w,y,n,eps);
    else if(n%256==0 && rows>=128) wide_residual<<<rows,32>>>(x,add,w,y,n,eps);
    else {
        combine<<<(rows*n+255)/256,256>>>(x,add,rows*n,false);
        normalize(x,w,y,n,eps,rows);
    }
}

// One thread owns the temporal window of one channel.
// Only the scan sees repeated Q/K heads. The projection, convolution and
// history keep their checkpoint widths. Tiled layouts permute within each
// key head, so copying the same lane also preserves the tiled representation.
__global__ void group_queries(const B* compact,B* expanded,int key,int key_heads,int groups,int values) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int qk=2*key_heads*key, width=qk*groups+values;
    if(i>=width) return;
    int src=i<qk*groups ? (i/key/groups)*key+i%key : i-qk*groups+qk;
    expanded[blockIdx.y*width+i]=compact[blockIdx.y*(qk+values)+src];
}

__global__ void filter(const B* x,B* history,const B* w,int channels,int taps,int rows,bool reset,B* result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=channels) return;
    history+=i*(taps-1); w+=i*taps;
    if(reset) for(int j=0;j<taps-1;++j) history[j]=B(0.f);
    for(int t=0;t<rows;++t) {
        B current=x[t*channels+i];
        float a=0;
        for(int j=0;j<taps-1;++j) a+=float(history[j])*float(w[j]);
        a=float(B(a+float(current)*float(w[taps-1])));
        for(int j=1;j<taps-1;++j) history[j-1]=history[j];
        history[taps-2]=current;
        result[t*channels+i]=B(a*sigmoid(a));
    }
}

// Long windows have a separate read-only input so every position can
// evaluate its causal filter concurrently. Publish the tail after the read.
template<bool Tiled=false>
__global__ void filter_window(const B* x,const B* history,const B* w,B* out,
                              int channels,int taps,bool reset,int qk=0) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=channels) return;
    int t=blockIdx.y;
    float a=0;
    for(int j=0;j<taps;++j) {
        int row=t+j+1-taps;
        float b=row>=0 ? float(x[row*channels+i]) : reset ? 0.f : float(history[i*(taps-1)+t+j]);
        a+=b*float(w[i*taps+j]);
    }
    a=float(B(a));
    out[t*channels+(Tiled && i<qk ? tile_index(i) : i)]=B(a*sigmoid(a));
}

// Reuse one channel's coefficients and sliding input across adjacent rows.
template<bool Tiled,int Rows>
__global__ void rolling_window(const B* x,const B* history,const B* w,B* out,
                               int channels,bool reset,int qk,int key=1,int groups=1) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=channels) return;
    int t=blockIdx.y*Rows;
    float a[Rows]={};
    float taps[4];
    #pragma unroll
    for(int j=0;j<4;++j) taps[j]=float(w[4*i+j]);
    #pragma unroll
    for(int j=0;j<Rows+3;++j) {
        int row=t+j-3;
        float v=row>=0 ? float(x[row*channels+i]) : reset ? 0.f : float(history[i*3+t+j]);
        #pragma unroll
        for(int r=0;r<Rows;++r)
            if(j>=r && j<r+4) a[r]+=v*taps[j-r];
    }
    int dest=Tiled && i<qk ? tile_index(i) : i;
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        float v=float(B(a[r]));
        B value=B(v*sigmoid(v));
        if(groups==1) out[(t+r)*channels+dest]=value;
        else {
            B* row=out+(t+r)*(channels+qk*(groups-1));
            if(dest<qk) {
                int first=dest+(dest/key)*key*(groups-1);
                for(int g=0;g<groups;++g) row[first+g*key]=value;
            } else row[dest+qk*(groups-1)]=value;
        }
    }
}

__global__ void save_tail(const B* tail,B* history,int channels,int length) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<channels) history[i*length+blockIdx.y]=tail[blockIdx.y*channels+i];
}

// Normalization factors and gates are shared by every value in a head.
template<bool Tiled=false,bool Log=false>
__global__ void controls(const B* packed,const B* a,const B* b,const B* bias,const float* log_rate,
                         float4* prepared,int heads,int keys,int values,int gate_padding=0,bool fused=false) {
    int h=blockIdx.x,head=h%heads;
    const B* q=packed+(h/heads)*heads*(2*keys+values)+head*keys;
    const B* k=q+heads*keys;
    float qq=0,kk=0;
    for(int j=threadIdx.x;j<keys;j+=32) {
        int at=Tiled ? tile_index(j) : j;
        float u=float(q[at]),z=float(k[at]);
        qq+=u*u; kk+=z*z;
    }
    float iq=rsqrtf(sum(qq)+1e-6f),ik=rsqrtf(sum(kk)+1e-6f);
    if(!threadIdx.x) {
        int offset=h+(h/heads)*gate_padding;
        float dt=float(a[offset])+float(bias[head]);
        float power=-expf(log_rate[head])*(dt>20 ? dt : log1pf(expf(dt)));
        float decay=Log ? power : expf(power);
        // Keep the gate in the FP32 control record until the state update.
        prepared[h]=make_float4(iq,ik,decay,fused ? sigmoid(float(b[offset])) : float(B(sigmoid(float(b[offset])))));
    }
}

// Adjacent value columns share one key/query stream. Keep each column's
// accumulation order and the runtime scale of the untiled scan.
template<int Width,int Columns>
__global__ void update(const B* packed,const float4* prepared,
                       float* state,B* out,int heads,int width,int values,int rows,bool reset) {
    int keys=Width ? Width : width;
    int col=(blockIdx.x*blockDim.y+threadIdx.y)*Columns,head=col/values,lane=threadIdx.x;
    state+=col*keys;
    float memory[Columns][Width ? Width/32 : 8];
    #pragma unroll
    for(int c=0;c<Columns;++c)
        for(int j=0;j<keys;j+=32) memory[c][j/32]=reset ? 0.f : state[c*keys+j+lane];
    for(int t=0;t<rows;++t) {
        const B* row=packed+t*heads*(2*keys+values);
        const B* q=row+head*keys;
        const B* k=q+heads*keys;
        float4 p=prepared[t*heads+head];
        float pred[Columns]={},delta[Columns],result[Columns]={};
        for(int j=0;j<keys;j+=32) {
            float raw=float(k[j+lane]);
            #pragma unroll
            for(int c=0;c<Columns;++c) {
                memory[c][j/32]*=p.z;
                pred[c]+=memory[c][j/32]*raw;
            }
        }
        #pragma unroll
        for(int c=0;c<Columns;++c) {
            float v=float(row[2*heads*keys+col+c]);
            delta[c]=(v-sum(pred[c])*p.y)*p.w;
        }
        for(int j=0;j<keys;j+=32) {
            float u=float(q[j+lane])*p.x,z=float(k[j+lane])*p.y;
            #pragma unroll
            for(int c=0;c<Columns;++c) {
                memory[c][j/32]+=delta[c]*z;
                result[c]+=memory[c][j/32]*u;
            }
        }
        #pragma unroll
        for(int c=0;c<Columns;++c) {
            float value=sum(result[c])*rsqrtf(float(width));
            if(!lane) out[t*heads*values+col+c]=B(value);
        }
    }
    #pragma unroll
    for(int c=0;c<Columns;++c)
        for(int j=0;j<keys;j+=32) state[c*keys+j+lane]=memory[c][j/32];
}
__global__ void gated_norm(B* x,const B* gate,const float* scale,int n,float eps,bool fused=false) {
    x+=blockIdx.x*n;gate+=blockIdx.x*n;
    float ss=0;
    for(int i=threadIdx.x;i<n;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(mean_square(sum(ss),n)+eps);
    for(int i=threadIdx.x;i<n;i+=32) {
        float g=float(gate[i]);
        float unit=float(x[i])*inv;
        x[i]=B((fused ? unit : float(B(unit)))*scale[i]*(g*sigmoid(g)));
    }
}

__global__ void rotate(B* x,const B* scale,int heads,int width,int span,int first,
                       float theta,float eps,int stride,const DecodeInput* step,bool fused=false,bool graph_rounding=false) {
    if(step) first=step->position;
    int row=blockIdx.x/heads;
    x+=blockIdx.x*stride;
    float ss=0;
    for(int i=threadIdx.x;i<width;i+=32) ss+=float(x[i])*float(x[i]);
    float inv=rsqrtf(mean_square(sum(ss),width)+eps);
    for(int i=threadIdx.x;i<width-span/2;i+=32) {
        if(i<span/2) {
            int j=i+span/2;
            // Round at the BF16 output. Keep both FP32 products distinct
            // so contraction cannot change one side of the rotation.
            float u=float(x[i])*inv*(1.f+float(scale[i]));
            float v=float(x[j])*inv*(1.f+float(scale[j]));
#ifdef MUXRT_TRIAL_PREFILL
            // Match the graph's FP32 exponent scaling and reciprocal boundaries.
            float angle=(first+row)*(1.f/powf(theta,2.f*i*(1.f/span)));
#else
            float angle=(first+row)*(graph_rounding ? 1.f/powf(theta,2.f*i*(1.f/span)) : powf(theta,-2.f*i/span));
#endif
            float c=cosf(angle),s=sinf(angle);
            if(fused) {
                x[i]=B(__fmul_rn(u,c)-__fmul_rn(v,s));
                x[j]=B(__fmul_rn(v,c)+__fmul_rn(u,s));
            } else {
                u=float(B(u)); v=float(B(v)); c=float(B(c)); s=float(B(s));
                x[i]=B(float(B(u*c))-float(B(v*s)));
                x[j]=B(float(B(v*c))+float(B(u*s)));
            }
        } else {
            int j=i+span/2;
            x[j]=B(float(x[j])*inv*(1.f+float(scale[j])));
        }
    }
}

__device__ void score_softmax(float* scores,int end) {
    float m=-INFINITY;
    for(int j=threadIdx.x%32;j<end;j+=32) m=fmaxf(m,scores[j]);
    for(int i=16;i;i>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,i));
    float z=0;
    for(int j=threadIdx.x%32;j<end;j+=32) z+=(scores[j]=expf(scores[j]-m));
    z=sum(z);
    for(int j=threadIdx.x%32;j<end;j+=32) scores[j]=float(B(scores[j]/z));
}

// A tile owns consecutive queries on one head. Reuse each value vector
// without changing the left-to-right accumulation of any output.
template<int Rows>
__global__ void attend_tile(const B* q,const B* k,const B* v,B* out,int heads,int kv,int width,int first,int stride,const DecodeInput* step) {
    static_assert(Rows==1 || Rows==8);
    if(step) first=step->position;
    extern __shared__ float scores[];
    int head=blockIdx.x%heads,t=(blockIdx.x/heads)*Rows,end=first+t+Rows;
    q+=(t*heads+head)*width*2;
    k+=head/(heads/kv)*width;v+=head/(heads/kv)*width;
    out+=(t*heads+head)*width;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int pos=warp;pos<end;pos+=8) {
        float dot[Rows]={};
        for(int i=lane;i<width;i+=32) {
            float key=float(k[pos*kv*width+i]);
            #pragma unroll
            for(int r=0;r<Rows;++r) dot[r]+=float(q[r*heads*2*width+i])*key;
        }
        #pragma unroll
        for(int r=0;r<Rows;++r) {
            float score=sum(dot[r]);
            if(!lane) scores[r*stride+pos]=float(B(float(B(score))*rsqrtf(float(width))));
        }
    }
    __syncthreads();
    if(warp<Rows) score_softmax(scores+warp*stride,first+t+warp+1);
    __syncthreads();
    int i=threadIdx.x;
    if(i>=width) return;
    float a[Rows]={};
    for(int j=0;j<=first+t;++j) {
        float x=float(v[j*kv*width+i]);
        #pragma unroll
        for(int r=0;r<Rows;++r) a[r]+=scores[r*stride+j]*x;
    }
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        for(int j=first+t+1;j<=first+t+r;++j) a[r]+=scores[r*stride+j]*float(v[j*kv*width+i]);
        out[r*heads*width+i]=B(float(B(a[r]))*float(B(sigmoid(float(q[(2*r*heads+1)*width+i])))));
    }
}
// Split the key search from the ordered value reduction. Rows use the
// original causal bound; padding is never read by the reduction.
__global__ void scores_for(const B* q,const B* k,float* scores,int heads,int kv,int width,int stride,const DecodeInput* step) {
    int end=step->position+1;
    int row=blockIdx.y,head=row;
    int pos=blockIdx.x*blockDim.y+threadIdx.y;
    if(pos>=end) return;
    q+=row*width*2;
    k+=(pos*kv+head/(heads/kv))*width;
    float dot=0;
    for(int i=threadIdx.x;i<width;i+=32) dot+=float(q[i])*float(k[i]);
    dot=sum(dot);
    if(!threadIdx.x) scores[row*stride+pos]=float(B(float(B(dot))*rsqrtf(float(width))));
}
__global__ void normalize_scores(float* scores,int stride,const DecodeInput* step) {
    int end=step->position+1;
    scores+=blockIdx.x*stride;
    score_softmax(scores,end);
}
// Stage a strip cooperatively. Only the first warp consumes it, keeping
// the serial FP32 reduction over the visible prefix in cache order.
__global__ void read_values(const B* q,const B* v,const float* scores,B* out,int heads,int kv,int width,int stride,const DecodeInput* step) {
    constexpr int strip=256;
    __shared__ float values[strip][32],weights[strip];
    int end=step->position+1;
    int head=blockIdx.y,lane=threadIdx.x,warp=threadIdx.y;
    int i=blockIdx.x*32+lane;
    v+=head/(heads/kv)*width;
    scores+=head*stride;
    float a=0;
    for(int base=0;base<end;base+=strip) {
        int n=min(strip,end-base);
        int t=warp*32+lane;
        if(t<n) weights[t]=scores[base+t];
        #pragma unroll
        for(int j=0;j<strip;j+=8)
            if(j+warp<n && i<width)
                values[j+warp][lane]=float(v[(base+j+warp)*kv*width+i]);
        __syncthreads();
        if(!warp && i<width) {
            #pragma unroll 16
            for(int j=0;j<n;++j) a+=weights[j]*values[j][lane];
        }
        __syncthreads();
    }
    if(!warp && i<width)
        out[head*width+i]=B(float(B(a))*float(B(sigmoid(float(q[(2*head+1)*width+i])))));
}
}
