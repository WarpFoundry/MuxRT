// Reuse BF16 fragments across four output tiles without changing K order.
template<int K,int Parts>
__global__ void partitioned_grid(Projection p,const B* x,float* y) {
    static_assert(Parts==1 || Parts==3);
    const unsigned lane=threadIdx.x%32,group=lane/4,pair=lane%4;
    const unsigned col=(blockIdx.x*4+threadIdx.x/32)*32,token=blockIdx.y*16;
    auto w=reinterpret_cast<const unsigned*>(p.values)+(col+group)*K/2+pair;
    auto input=reinterpret_cast<const unsigned*>(x)+(token+group)*K/2+pair;
    float part[Parts][2][2][4]={};
    #pragma unroll 4
    for(unsigned k=0;k<((K/64+Parts-1)/Parts)*32;k+=8) {
        #pragma unroll
        for(int s=0;s<Parts;++s) {
            unsigned j=(k/32*Parts+s)*32+k%32;
            if(j>=K/2)continue;
            #pragma unroll
            for(int m=0;m<2;++m) {
                auto v=w+j+m*8*K;
                #pragma unroll
                for(int n=0;n<2;++n) {
                    auto b=input+j+n*4*K;
                    auto& a=part[s][m][n];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3])
                        : "r"(v[0]),"r"(v[4*K]),"r"(v[4]),"r"(v[4*K+4]),"r"(b[0]),"r"(b[4]));
                }
            }
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m) {
        #pragma unroll
        for(int n=0;n<2;++n) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                float v=0;
                #pragma unroll
                for(int s=0;s<Parts;++s)v=__fadd_rn(v,part[s][m][n][i]);
                unsigned r=token+n*8+pair*2+(i&1),c=col+m*16+group+(i/2)*8;
                y[r*p.rows+c]=v;
            }
        }
    }
}
