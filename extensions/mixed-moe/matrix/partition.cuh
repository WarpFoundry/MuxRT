#include "grid.cuh"
// A warp computes 16 output channels by 8 rows. Each lane loads
// two adjacent BF16 elements per fragment register. The wide input
// uses three or four interleaved 64-column tile sequences with FP32 partials.
template<int K,int Parts>
__global__ void partitioned(Projection p,const B* x,float* y,unsigned rows,unsigned first) {
    static_assert(K%64==0);
    const unsigned lane=threadIdx.x%32,group=lane/4,pair=lane%4;
    const unsigned col=(blockIdx.x*4+threadIdx.x/32)*16,token=blockIdx.y*8;
    if(col>=p.rows)return;
    const unsigned wr=col+group,xr=token+group;
    auto weight=reinterpret_cast<const unsigned*>(p.values);
    auto input=reinterpret_cast<const unsigned*>(x)+(xr<rows?xr:0)*K/2+pair;
    float part[Parts][Parts==4?3:1][4]={};
    #pragma unroll 4
    for(unsigned k=0;k<((K/64+Parts-1)/Parts)*32;k+=8) {
        #pragma unroll
        for(int s=0;s<Parts;++s){
            const unsigned j=(k/32*Parts+s)*32+k%32;
            if(j>=K/2)continue;
            auto w=weight+(wr<p.rows?wr:0)*K/2+pair+j;
            const unsigned b0=wr+8<p.rows?w[4*K]:0;
            const unsigned b1=wr+8<p.rows?w[4*K+4]:0;
            // For four partitions the first and last steps of each tile
            // share a chain. The other two update independent chains.
            auto& a=part[s][Parts==4 ? (k/8%4)%3 : 0];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3])
                : "r"(w[0]),"r"(b0),"r"(w[4]),"r"(b1),"r"(input[j]),"r"(input[j+4]));
        }
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        const unsigned r=token+pair*2+(i&1),c=wr+(i/2)*8;
        float v=0;
        #pragma unroll
        for(int s=0;s<Parts;++s){
            float p0=part[s][0][i];
            if constexpr (Parts==4){
                float p1=part[s][1][i],p2=part[s][2][i];
                // Rotate the merge order across successive eight-row bands.
                const int phase=(first/8+blockIdx.y)%4;
                p0=phase==1 ? (p2+p0)+p1 : phase==2 ? (p1+p2)+p0 : (p0+p1)+p2;
            }
            v=__fadd_rn(v,p0);
        }
        if(r<rows && c<p.rows)y[r*p.rows+c]=v;
    }
}
template<int K,int Parts>
inline void matrix(Projection p,const B* x,float* out,unsigned rows,unsigned first=0) {
    if(p.cols!=K || p.encoding!=Encoding::BF16 || p.global!=1.f ||
       ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(p.values))&3))
        throw std::invalid_argument("matrix geometry");
    if constexpr (Parts==1 || Parts==3) {
        if (p.rows%128==0 && rows%16==0) {
            partitioned_grid<K,Parts><<<dim3(p.rows/128,rows/16),128>>>(p,x,out);
            checked(cudaGetLastError());
            return;
        }
    }
    partitioned<K,Parts><<<dim3((p.rows+63)/64,(rows+7)/8),128>>>(p,x,out,rows,first);
    checked(cudaGetLastError());
}
