#pragma once
#include "../ops.cuh"
namespace hybrid {
namespace chunk {
// qkv is free after convolution. The output buffer is free until the
// output projection. One record per head per 16 rows occupies 544 BF16
// slots there. Never enlarge the worker pool or pad the persistent KV.
constexpr int record_size=544;
inline int padded_rows(int n,int taps,int limit,int key,int value,int hidden,int heads) {
    int rows=(n+15)/16*16;
    if(n<16 || n<taps || rows>limit || key!=128 || value!=key ||
       size_t(rows/16)*record_size*heads>size_t(n)*hidden) return 0;
    return rows;
}
// The largest complete tile is also the least restrictive scratch test.
// If it cannot run, no smaller or partially filled tile can run either.
inline unsigned alignment(int limit,int taps,int key,int value,int hidden,int heads) {
    int complete=limit/16*16;
    return padded_rows(complete,taps,limit,key,value,hidden,heads) ? 16u : 1u;
}
__device__ __forceinline__ int lane_index(int r,int c) {
    return ((r%8)*4+(c%8)/2)*8+(r/8)*4+(c%16)/8*2+c%2;
}
// One block builds a 16-row local causal operator for one head.
// Each matrix is packed in the operand order consumed by a warp.
template<int K>
__global__ void build(const B* window,const float4* params,B* vectors,B* weights,
                      int heads,int values,int steps) {
    using namespace nvcuda::wmma;
    int b=blockIdx.x,h=b%heads,t=b/heads*16;
    int i=threadIdx.x,r=i/16,c=i%16;
    int stride=(2*K+values)*heads;
    __shared__ __align__(32) B q[16*K],k[16*K];
    __shared__ __align__(32) float gram[2][256],tri[2][256],inv[2][256];
    __shared__ float4 gates[16];
    if(i<16) gates[i]=t+i<steps?params[(t+i)*heads+h]:make_float4(0,0,0,0);
    __syncthreads();
    float4 p=gates[r];
    float before=0,after=0,interval=0;
    #pragma unroll
    for(int j=0;j<16;++j) {
        if(j<=r) before+=gates[j].z;
        if(15-j>r) after+=gates[15-j].z;
        if(j>c && j<=r) interval+=gates[j].z;
    }
    float f=expf(before),g=expf(after),s=rsqrtf(float(K));
    window+=min(t+r,steps-1)*stride+h*K;
    vectors+=b*48*K;
    weights+=b*record_size;
    if(c==0) weights[512+r]=B(p.w);
    if(i==240) *reinterpret_cast<float*>(weights+528)=f;
    #pragma unroll
    for(int j=c;j<K;j+=16) {
        float a=float(window[j])*p.x,d=float(window[heads*K+j])*p.y;
        int pos=r*K+j;
        q[pos]=B(a);k[pos]=B(d);
        vectors[j/16*256+lane_index(r,j)]=B(a*f*s);
        vectors[16*K+j/16*256+lane_index(r,j)]=B(d*f);
        vectors[32*K+j/16*256+lane_index(j%16,r)]=B(d*g);
    }
    __syncthreads();
    int warp=i/32;
    if(warp<2) {
        fragment<accumulator,16,16,16,float> acc;
        fill_fragment(acc,0.f);
        #pragma unroll
        for(int j=0;j<K;j+=16) {
            fragment<matrix_a,16,16,16,B,row_major> a;
            fragment<matrix_b,16,16,16,B,col_major> bmat;
            load_matrix_sync(a,(warp?q:k)+j,K);
            load_matrix_sync(bmat,k+j,K);
            mma_sync(acc,a,bmat,acc);
        }
        store_matrix_sync(gram[warp],acc,16,mem_row_major);
    }
    __syncthreads();
    float coeff=expf(interval);
    weights[256+lane_index(r,c)]=B(c<=r ? gram[1][i]*coeff*s : 0.f);
    float lower=c<r ? gram[0][i]*p.w*coeff : 0.f;
    tri[0][i]=lower;
    inv[0][i]=float(c==r)-lower;
    #pragma unroll
    for(int pass=0;pass<3;++pass) {
        __syncthreads();
        int l=pass&1;
        float a=0;
        #pragma unroll
        for(int j=0;j<16;++j) {
            float v=tri[l][16*j+c];
            a+=tri[l][16*r+j]*v;

        }
        tri[1-l][i]=a;
        __syncthreads();
        float d=inv[l][i];
        #pragma unroll
        for(int j=0;j<16;++j) d+=inv[l][16*r+j]*tri[1-l][16*j+c];
        inv[1-l][i]=d;
    }
    weights[lane_index(r,c)]=B(inv[1][i]);
}

struct Tile {float v[8];};
struct HalfTile {unsigned a[4];};
__device__ HalfTile pack(const Tile& src) {
    HalfTile ret;
    #pragma unroll
    for(int j=0;j<4;j++) ret.a[j]=unsigned(__bfloat16_as_ushort(B(src.v[2*j])))|(unsigned(__bfloat16_as_ushort(B(src.v[2*j+1])))<<16);
    return ret;
}
__device__ __forceinline__ void product(Tile& dst,HalfTile x,const B* transposed) {
    uint4 pair=reinterpret_cast<const uint4*>(transposed)[threadIdx.x];
    #pragma unroll
    for(int j=0;j<2;++j) {
        unsigned lo=j?pair.z:pair.x,hi=j?pair.w:pair.y;
        float* f=dst.v+4*j;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3])
                     : "r"(x.a[0]),"r"(x.a[1]),"r"(x.a[2]),"r"(x.a[3]),"r"(lo),"r"(hi));
    }
}
__device__ int row(int j) { return threadIdx.x/4+((j>>1)&1)*8; }
__device__ int col(int j) { return threadIdx.x%4*2+(j&1)+(j/4)*8; }
template<int K>
__global__ void run(const B* window,const B* vectors,const B* weights,
                    float* state,B* out,int heads,int values,int steps,bool reset) {
    int base=blockIdx.x*16,head=base/values,stride=(2*K+values)*heads;
    Tile memory[K/16];
    #pragma unroll
    for(int k=0;k<K/16;k++) {
        #pragma unroll
        for(int j=0;j<8;++j)
            memory[k].v[j]=reset?0.f:state[(base+row(j))*K+k*16+col(j)];
    }
    for(int t=0;t<steps;t+=16) {
        int index=(t/16)*heads+head;
        const B* data=vectors+index*48*K;
        const B* op=weights+index*record_size;
        Tile pred={},result={};
        float decay=*reinterpret_cast<const float*>(op+528);
        #pragma unroll
        for(int k=0;k<K/16;k++) {
            HalfTile shadow=pack(memory[k]);
            product(pred,shadow,data+16*K+k*256);
            product(result,shadow,data+k*256);
        }
        #pragma unroll
        for(int j=0;j<8;++j) {
            if(t+col(j)>=steps) {pred.v[j]=0;continue;}
            float v=float(window[(t+col(j))*stride+2*K*heads+base+row(j)]);
            pred.v[j]=(v-pred.v[j])*float(op[512+col(j)]);
        }
        Tile u={};
        product(u,pack(pred),op);
        HalfTile update=pack(u);
        product(result,update,op+256);
        #pragma unroll
        for(int j=0;j<8;++j)
            if(t+col(j)<steps) out[(t+col(j))*heads*values+base+row(j)]=B(result.v[j]);
        #pragma unroll
        for(int k=0;k<K/16;k++) {
            #pragma unroll
            for(int j=0;j<8;++j) memory[k].v[j]*=decay;
            product(memory[k],update,data+32*K+k*256);
        }
    }
    #pragma unroll
    for(int k=0;k<K/16;k++) {
        #pragma unroll
        for(int j=0;j<8;++j) state[(base+row(j))*K+k*16+col(j)]=memory[k].v[j];
    }
}
}}
