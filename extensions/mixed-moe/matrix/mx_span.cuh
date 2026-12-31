#pragma once
// Included in mixed_moe after Projection and checked. One warp owns
// the full reduction for its rectangle, independent of input length.
namespace mx_span {
// Nonzero DecodeCols specializes single-row launches only.
template<int M,int N,int DecodeCols=0>
__device__ __forceinline__ void rectangle(Projection p,const uint8_t* x,float* y,unsigned rows,unsigned col) {
    if (col>=p.rows) return;
    unsigned row=blockIdx.y*N*8;
    unsigned g=threadIdx.x%32/4,c=threadIdx.x%4,k=DecodeCols?DecodeCols:p.cols;
    float sums[M][N][4]={};
    #pragma unroll (DecodeCols?8:1)
    for (unsigned j=0;j<k/32;++j) {
        unsigned a[M][4],b[N][2],sa[M],sb[N];
        #pragma unroll
        for (int i=0;i<M;++i) {
            unsigned o=col+i*16+g;
            auto w=reinterpret_cast<const unsigned*>(p.values+o*k)+j*8+c;
            a[i][0]=w[0]; a[i][1]=w[2*k];
            a[i][2]=w[4]; a[i][3]=w[2*k+4];
            sa[i]=p.scales[(o+(c%2)*8)*(k/32)+j];
        }
        #pragma unroll
        for (int t=0;t<N;++t) {
            unsigned r=DecodeCols ? 0 : min(row+8*t+g,rows-1);
            auto v=reinterpret_cast<const unsigned*>(x+r*k)+j*8+c;
            b[t][0]=v[0]; b[t][1]=v[4];
            sb[t]=x[rows*k+r*(k/32)+j];
        }
        #pragma unroll
        for (int i=0;i<M;++i) {
            #pragma unroll
            for (int t=0;t<N;++t) {
                auto& s=sums[i][t];
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
                    : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                    : "r"(a[i][0]),"r"(a[i][1]),"r"(a[i][2]),"r"(a[i][3]),
                      "r"(b[t][0]),"r"(b[t][1]),"r"(sa[i]),"r"(sb[t]));
            }
        }
    }
    #pragma unroll
    for (int t=0;t<N;++t) {
        #pragma unroll
        for (int r=0;r<2;++r) {
            unsigned token=row+8*t+2*c+r;
            if (DecodeCols ? token!=0 : token>=rows) continue;
            #pragma unroll
            for (int i=0;i<M;++i) {
                auto out=y+token*p.rows+col+16*i+g;
                out[0]=sums[i][t][r]*p.global;
                out[8]=sums[i][t][r+2]*p.global;
            }
        }
    }
}
template<int M,int N,int DecodeCols=0>
__global__ void grid(Projection p,const uint8_t* x,float* y,unsigned rows) {
    unsigned col=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*(M*16);
    rectangle<M,N,DecodeCols>(p,x,y,rows,col);
}

// Assign one warp to one output rectangle. Aligned projection boundaries
// need no padding, even for small gates alongside much larger projections.
template<int M,int N,int DecodeCols,class Group>
__global__ void joined(const __grid_constant__ Group group,const uint8_t* x,unsigned rows) {
    unsigned col=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*(M*16);
    // After a match the local column stays in range for the rest of the scan.
    auto t=group.items[0];
    #pragma unroll
    for (unsigned i=1;i<sizeof(group.items)/sizeof(t);++i) {
        if (col>=t.p.rows) { col-=t.p.rows; t=group.items[i]; }
    }
    rectangle<M,N,DecodeCols>(t.p,x,t.out,rows,col);
}
template<class Group>
inline void dispatch_2048(const Group& group,const uint8_t* packed,unsigned rows) {
    unsigned total=0;
    bool wide=rows>=24;
    for (auto t:group.items) {
        total+=t.p.rows;
        wide=wide && t.p.rows%32==0;
    }
    if (rows==1)
        joined<1,1,2048><<<total/16,32>>>(group,packed,rows);
    else if (wide)
        joined<2,4,0><<<dim3((total+127)/128,(rows+31)/32),128>>>(group,packed,rows);
    else
        joined<1,1,0><<<dim3((total+63)/64,(rows+7)/8),128>>>(group,packed,rows);
    checked(cudaGetLastError());
}
inline bool eligible(Projection p) {
    return p.encoding==Encoding::MXFP8 && p.rows%16==0 && p.cols%32==0 &&
           reinterpret_cast<uintptr_t>(p.values)%4==0;
}
inline void apply(Projection p,const uint8_t* x,float* y,unsigned n) {
    if (uniform_matrix && n==1) {
        if (p.cols==2048) grid<1,1,2048><<<p.rows/16,32>>>(p,x,y,n);
        else if (p.cols==4096) grid<1,1,4096><<<p.rows/16,32>>>(p,x,y,n);
        else if (p.cols==512) grid<1,1,512><<<p.rows/16,32>>>(p,x,y,n);
        else grid<1,1><<<dim3((p.rows+63)/64,1),128>>>(p,x,y,n);
        checked(cudaGetLastError());
        return;
    }
    if (n>=24 && !(p.rows%32))
        grid<2,4><<<dim3((p.rows+127)/128,(n+31)/32),128>>>(p,x,y,n);
    else
        grid<1,1><<<dim3((p.rows+63)/64,(n+7)/8),128>>>(p,x,y,n);
    checked(cudaGetLastError());
}
inline uint8_t* pack(const __nv_bfloat16* x,float* scratch,unsigned count) {
    auto data=reinterpret_cast<uint8_t*>(scratch);
    muxrt::cuda::mx_tile::prepare<<<(count+127)/128,128>>>(x,data,count);
    checked(cudaGetLastError());
    return data;
}
}
