// The two projections consume the same normalized rows and use the same
// three FP32 reduction chains. Give each chain a separate grid plane.
template<bool tail,unsigned N=4>
__global__ void mixer_planes(Projection down,Projection gate,const B* x,float* partial,unsigned rows) {
    constexpr unsigned K=8192;
    const unsigned lane=threadIdx.x%32,g=lane/4,c=lane%4;
    const unsigned col=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*16,token=blockIdx.y*8*N;
    if (col>256) return;
    const unsigned plane=blockIdx.z;
    const unsigned row=col<256 ? col+g : g%4;
    auto weight=reinterpret_cast<const unsigned*>(col<256 ? down.values : gate.values)+row*K/2+c;
    auto input=reinterpret_cast<const unsigned*>(x)+c;
    float sums[N][4]={};
    #pragma unroll 4
    for (unsigned j=plane*32;j<K/2;j+=96) {
        #pragma unroll
        for (int i=0;i<32;i+=8) {
            auto a=weight+j+i;
            unsigned a0=a[0],a1=col<256 ? a[4*K] : 0;
            unsigned a2=a[4],a3=col<256 ? a[4*K+4] : 0;
            #pragma unroll
            for (int n=0;n<N;++n) {
                unsigned r=token+n*8+g;
                auto b=input+j+i+(tail && r>=rows ? 0 : r)*K/2;
                auto& s=sums[n];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[0]),"r"(b[4]));
            }
        }
    }
    #pragma unroll
    for (int n=0;n<N;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            unsigned r=token+n*8+2*c+(i&1),d=col+g+(i/2)*8;
            if (d<260 && (!tail || r<rows)) partial[(r*3+plane)*260+d]=sums[n][i];
        }
    }
}

__global__ void finish_mixer(const float* partial,B* mid,float* gains) {
    unsigned i=threadIdx.x;
    partial+=blockIdx.x*780;
    float x=__fadd_rn(__fadd_rn(partial[i],partial[i+260]),partial[i+520]);
    float z=round_bf(x)/4.f;
    mid[blockIdx.x*256+i]=__float2bfloat16(z*sigmoid(z));
    if (i<4) {
        partial+=256;
        gains[blockIdx.x*4+i]=__fadd_rn(__fadd_rn(partial[i],partial[i+260]),partial[i+520]);
    }
}

// Produce all four groups for each output together. Each lane keeps
// adjacent channels and reads the residual directly for the final gate.
template<bool tail>
__global__ void mixer_expand(Projection up,const B* mid,const B* norm,B* out,unsigned rows) {
    constexpr unsigned K=256,M=4;
    const unsigned lane=threadIdx.x%32,g=lane/4,c=lane%4;
    const unsigned col=(blockIdx.x*4+threadIdx.x/32)*8,token=blockIdx.y*M*16;
    auto weight=reinterpret_cast<const unsigned*>(up.values)+(col+g)*K/2+c;
    auto input=reinterpret_cast<const unsigned*>(mid)+c;
    float sums[4][M][4]={};
    #pragma unroll 4
    for (unsigned j=0;j<K/2;j+=8) {
        #pragma unroll
        for (int group=0;group<4;++group) {
            auto b=weight+j+group*2048*K/2;
            #pragma unroll
            for (int m=0;m<M;++m) {
                unsigned r=token+m*16+g;
                auto a=input+j+(tail && r>=rows ? 0 : r)*K/2;
                unsigned h=tail && r+8>=rows ? 0 : a[4*K];
                unsigned l=tail && r+8>=rows ? 0 : a[4*K+4];
                auto& s=sums[group][m];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                    : "r"(a[0]),"r"(h),"r"(a[4]),"r"(l),"r"(b[0]),"r"(b[4]));
            }
        }
    }
    #pragma unroll
    for (int m=0;m<M;++m) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            unsigned r=token+m*16+g+(i/2)*8,d=col+c*2+(i&1);
            if (tail && r>=rows) continue;
            float sum=0;
            #pragma unroll
            for (int group=0;group<4;++group) {
                float gate=round_bf(sigmoid(round_bf(sums[group][m][i])));
                sum+=round_bf(float(norm[r*8192+group*2048+d])*gate);
            }
            out[r*2048+d]=__float2bfloat16(sum/4.f);
        }
    }
}

template<bool tail>
inline void mix_tiles(Projection down,Projection gate,Projection up,const B* norm,
                        float* partial,B* mid,float* gains,B* out,unsigned rows) {
    mixer_planes<tail><<<dim3(5,(rows+31)/32,3),128>>>(down,gate,norm,partial,rows);
    finish_mixer<<<rows,256>>>(partial,mid,gains);
    mixer_expand<tail><<<dim3(64,(rows+63)/64),128>>>(up,mid,norm,out,rows);
    checked(cudaGetLastError());
}

// The projection bank is dead after normalization. Use 3*(256+4)
// floats per row there, then consume the BF16 bottleneck in place.
inline void prefill_mix(Projection down,Projection gate,Projection up,const B* norm,
                        float* partial,B* mid,float* gains,B* out,unsigned rows) {
    auto valid=[](Projection p,unsigned n,unsigned k) {
        return p.rows==n && p.cols==k && p.encoding==Encoding::BF16 && p.global==1.f &&
               p.values && !(reinterpret_cast<uintptr_t>(p.values)&3);
    };
    if (!valid_span(rows) || !valid(down,256,8192) || !valid(gate,4,8192) || !valid(up,8192,256) ||
        ((reinterpret_cast<uintptr_t>(mid)|reinterpret_cast<uintptr_t>(norm))&3))
        throw std::invalid_argument("matrix mixer geometry");
    if (rows%64) mix_tiles<true>(down,gate,up,norm,partial,mid,gains,out,rows);
    else mix_tiles<false>(down,gate,up,norm,partial,mid,gains,out,rows);
}
