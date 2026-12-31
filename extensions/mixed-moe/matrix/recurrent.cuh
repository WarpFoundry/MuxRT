// After causal convolution its input workspace holds normalized FP32 Q/K.
// Two value heads share each query/key head. Reuse the dead projection
// outputs for decay and correction gain.
__global__ void prepare_delta(const B* qkv,float* rates,float* gains,
                              const B* log_rate,const B* bias,float* normalized) {
    unsigned i=threadIdx.x,h=blockIdx.x,r=blockIdx.y;
    unsigned j=h*128+i;
    float u=float(qkv[r*8192+j]),v=float(qkv[r*8192+2048+j]);
    float nq=rsqrtf(block_sum<128>(u*u)+1.e-6f);
    float nk=rsqrtf(block_sum<128>(v*v)+1.e-6f);
    normalized[r*4096+j]=u*nq*rsqrtf(128.f);
    normalized[r*4096+2048+j]=v*nk;
    if (i<2) {
        unsigned head=2*h+i,index=r*32+head;
        float a=round_bf(rates[index])+float(bias[head]);
        rates[index]=expf(-expf(float(log_rate[head]))*(fmaxf(a,0.f)+log1pf(expf(-fabsf(a)))));
        gains[index]=round_bf(sigmoid(round_bf(gains[index])));
    }
}

// One warp owns 32 independent columns. Preserve both FP32 dependency
// chains in key-channel order and commit state only at the end of the span.
__global__ void advance_delta(float* state,const B* qkv,const float* rates,
                              const float* gains,const float* normalized,B* values,unsigned rows) {
    unsigned i=blockIdx.x*32+threadIdx.x,h=blockIdx.y,ch=h*128+i;
    float* col=state+h*16384+i;
    float column[128];
    #pragma unroll
    for (int j=0;j<128;++j) column[j]=col[128*j];
    for (unsigned row=0;row<rows;++row) {
        auto q=normalized+row*4096+h/2*128,k=q+2048;
        float query[4],key[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            query[j]=q[j*32+threadIdx.x];
            key[j]=k[j*32+threadIdx.x];
        }
        float decay=rates[row*32+h],predicted=0;
        #pragma unroll
        for (int j=0;j<128;++j) predicted+=__shfl_sync(0xffffffff,key[j/32],j%32)*(column[j]*decay);
        float correction=(float(qkv[row*8192+4096+ch])-predicted)*gains[row*32+h];
        float value=0;
        #pragma unroll
        for (int j=0;j<128;++j) {
            float next=fmaf(column[j],decay,__fmul_rn(__shfl_sync(0xffffffff,key[j/32],j%32),correction));
            column[j]=next;
            value+=__shfl_sync(0xffffffff,query[j/32],j%32)*next;
        }
        values[row*4096+ch]=__float2bfloat16(value);
    }
    #pragma unroll
    for (int j=0;j<128;++j) col[128*j]=column[j];
}

__global__ void finish_delta(const B* scale,const float* z,B* out) {
    unsigned i=threadIdx.x,ch=blockIdx.x*128+i;
    float value=float(out[ch]);
    float norm=rsqrtf(block_sum<128>(value*value)/128+1.e-6f);
    out[ch]=__float2bfloat16(round_bf(float(scale[i])*round_bf(value*norm))*sigmoid(round_bf(z[ch])));
}

inline void recurrent_span(float* state,const B* qkv,float* a,float* b,
                           const B* log_rate,const B* bias,const B* scale,const float* z,B* out,
                           unsigned rows,float* normalized) {
    if (rows<32) {
        delta_span<<<32,128>>>(state,qkv,a,b,log_rate,bias,scale,z,out,rows);
        return;
    }
    prepare_delta<<<dim3(16,rows),128>>>(qkv,a,b,log_rate,bias,normalized);
    advance_delta<<<dim3(4,32),32>>>(state,qkv,a,b,normalized,out,rows);
    finish_delta<<<32*rows,128>>>(scale,z,out);
}
