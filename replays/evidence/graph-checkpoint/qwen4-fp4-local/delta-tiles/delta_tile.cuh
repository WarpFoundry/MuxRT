#pragma once
#include <mma.h>
namespace mixed_moe {
namespace wm=nvcuda::wmma;
using MatA=wm::fragment<wm::matrix_a,16,16,16,B,wm::row_major>;
using MatB=wm::fragment<wm::matrix_b,16,16,16,B,wm::row_major>;
using MatT=wm::fragment<wm::matrix_b,16,16,16,B,wm::col_major>;
using Acc=wm::fragment<wm::accumulator,16,16,16,float>;

struct alignas(32) DeltaTile {
    B query[2048],key[2048],tail[2048],score[256],solve[256];
    float beta[16],retain;
};
static_assert(sizeof(DeltaTile)*32<=16*8192*sizeof(float));

__global__ void prepare_delta(DeltaTile* tiles,const B* qkv,const float* a,const float* b,
                              const B* log_rate,const B* bias,unsigned rows) {
    unsigned h=blockIdx.x,start=16*blockIdx.y,t=threadIdx.x;
    unsigned lane=t%32,warp=t/32;
    auto& tile=tiles[blockIdx.y*32+h];
    __shared__ __align__(32) B q[2048],k[2048];
    __shared__ __align__(32) float lower[256],score[256],inv[256],power[256];
    __shared__ float logd[16],before[16],after[16],beta[16];
    if (t<16) {
        unsigned r=start+t,index=r*32+h;
        float rate=r<rows ? round_bf(a[index])+float(bias[h]) : 0.f;
        logd[t]=r<rows ? -expf(float(log_rate[h]))*(fmaxf(rate,0.f)+log1pf(expf(-fabsf(rate)))) : 0.f;
        tile.beta[t]=beta[t]=r<rows ? round_bf(sigmoid(round_bf(b[index]))) : 0.f;
    }
    __syncthreads();
    if (t<16) {
        float prefix=0,suffix=0;
        for(int j=0;j<=int(t);++j) prefix+=logd[j];
        for(int j=15;j>int(t);--j) suffix+=logd[j];
        before[t]=expf(prefix);
        after[t]=expf(suffix);
        if (t==15) tile.retain=before[t];
    }
    __syncthreads();
    for(unsigned r=warp;r<16;r+=8) {
        float u[4],v[4],uu=0,vv=0;
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            unsigned pos=(start+r)*8192+(h/2)*128+lane+j*32;
            u[j]=start+r<rows ? float(qkv[pos]) : 0.f;
            v[j]=start+r<rows ? float(qkv[pos+2048]) : 0.f;
            uu+=u[j]*u[j]; vv+=v[j]*v[j];
        }
        for (int d=16;d;d/=2) {
            uu+=__shfl_xor_sync(0xffffffff,uu,d);
            vv+=__shfl_xor_sync(0xffffffff,vv,d);
        }
        float nq=rsqrtf(uu+1.e-6f),nk=rsqrtf(vv+1.e-6f);
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            unsigned pos=r*128+lane+j*32;
            float x=u[j]*nq,y=v[j]*nk;
            q[pos]=B(x); k[pos]=B(y);
            tile.query[pos]=B(x*before[r]*rsqrtf(128.f));
            tile.key[pos]=B(y*before[r]);
            tile.tail[pos]=B(y*after[r]);
        }
    }
    __syncthreads();
    if (warp<2) {
        Acc product;
        wm::fill_fragment(product,0.f);
        for (unsigned j=0;j<128;j+=16) {
            MatA lhs; MatT rhs;
            wm::load_matrix_sync(lhs,(warp?q:k)+j,128);
            wm::load_matrix_sync(rhs,k+j,128);
            wm::mma_sync(product,lhs,rhs,product);
        }
        wm::store_matrix_sync(warp ? score : lower,product,16,wm::mem_row_major);
    }
    __syncthreads();
    unsigned row=t/16,col=t%16;
    float logspan=0;
    for (unsigned j=col+1;j<=row;++j) logspan+=logd[j];
    float factor=row>=col ? expf(logspan) : 0.f;
    tile.score[t]=B(score[t]*factor*rsqrtf(128.f));
    // Invert the unit triangular feedback matrix by doubling the
    // solved bandwidth at each iteration. No state is read here.
    power[t]=row>col ? -lower[t]*beta[row]*factor : 0.f;
    inv[t]=float(row==col);
    __syncthreads();
    for (int span=1;span<16;span*=2) {
        float next=inv[t],square=0;
        #pragma unroll
        for (int j=0;j<16;++j) {
            next+=inv[row*16+j]*power[j*16+col];
            square+=power[row*16+j]*power[j*16+col];
        }
        __syncthreads();
        inv[t]=next; power[t]=square;
        __syncthreads();
    }
    tile.solve[t]=B(inv[t]);
}

// Each warp owns a disjoint 16-column strip of the master state.
__global__ void advance_delta(const DeltaTile* tiles,float* state,const B* qkv,B* out,unsigned rows) {
    unsigned lane=threadIdx.x,h=blockIdx.x,v=blockIdx.y*16;
    __shared__ __align__(32) B shadow[2048],rhs[256];
    __shared__ __align__(32) float temp[256];
    float master[64];
    float* root=state+h*16384+v;
    #pragma unroll
    for (int j=0;j<64;++j) master[j]=root[(2*j+lane/16)*128+lane%16];
    for (unsigned pos=0;pos<rows;pos+=16) {
        const auto& tile=tiles[(pos/16)*32+h];
        #pragma unroll
        for (int j=0;j<64;++j) shadow[32*j+lane]=B(master[j]);
        __syncwarp();
        Acc prediction,output;
        wm::fill_fragment(prediction,0.f);
        wm::fill_fragment(output,0.f);
        for(int k=0;k<128;k+=16) {
            MatA key,query; MatB memory;
            wm::load_matrix_sync(key,tile.key+k,128);
            wm::load_matrix_sync(query,tile.query+k,128);
            wm::load_matrix_sync(memory,shadow+k*16,16);
            wm::mma_sync(prediction,key,memory,prediction);
            wm::mma_sync(output,query,memory,output);
        }
        wm::store_matrix_sync(temp,prediction,16,wm::mem_row_major);
        __syncwarp();
        for(unsigned j=lane;j<256;j+=32) {
            unsigned r=pos+j/16;
            float value=r<rows ? float(qkv[r*8192+4096+h*128+v+j%16]) : 0.f;
            rhs[j]=B((value-temp[j])*tile.beta[j/16]);
        }
        __syncwarp();
        MatA inv,attention; MatB residual,update;
        Acc correction;
        wm::load_matrix_sync(inv,tile.solve,16);
        wm::load_matrix_sync(residual,rhs,16);
        wm::fill_fragment(correction,0.f);
        wm::mma_sync(correction,inv,residual,correction);
        wm::store_matrix_sync(temp,correction,16,wm::mem_row_major);
        __syncwarp();
        for(int j=lane;j<256;j+=32) rhs[j]=B(temp[j]);
        __syncwarp();
        wm::load_matrix_sync(update,rhs,16);
        wm::load_matrix_sync(attention,tile.score,16);
        wm::mma_sync(output,attention,update,output);
        wm::store_matrix_sync(temp,output,16,wm::mem_row_major);
        __syncwarp();
        for(unsigned j=lane;j<256;j+=32)
            if(pos+j/16<rows) out[(pos+j/16)*4096+h*128+v+j%16]=B(temp[j]);
        __syncwarp();
        #pragma unroll
        for(int k=0;k<8;++k) {
            wm::fragment<wm::matrix_a,16,16,16,B,wm::col_major> keys;
            wm::load_matrix_sync(keys,tile.tail+16*k,128);
            Acc change;
            wm::fill_fragment(change,0.f);
            wm::mma_sync(change,keys,update,change);
            wm::store_matrix_sync(temp,change,16,wm::mem_row_major);
            __syncwarp();
            #pragma unroll
            for(int j=0;j<8;++j) {
                auto& val=master[k*8+j];
                val=val*tile.retain+temp[j*32+lane];
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int j=0;j<64;++j) root[(2*j+lane/16)*128+lane%16]=master[j];
}

__global__ void finish_delta(B* out,const B* scale,const float* z) {
    unsigned i=threadIdx.x,ch=blockIdx.x*128+i;
    float value=float(out[ch]);
    float norm=rsqrtf(block_sum<128>(value*value)/128+1.e-6f);
    out[ch]=B(round_bf(float(scale[i])*round_bf(value*norm))*sigmoid(round_bf(z[ch])));
}
}
