#pragma once
#include <cuda_bf16.h>
#include <muxrt/bf16_mma.cuh>
#include <type_traits>

namespace muxrt::cuda::projection {
using B=__nv_bfloat16;

// Both loaders produce the same 16-byte fragment for a given lane.
__device__ inline uint4 pack_fragment(const unsigned* panel,int inputs,int i) {
    int lane=i%32, j=(lane/4)*(inputs/2)+(i/32)*8+lane%4;
    return make_uint4(panel[j],panel[4*inputs+j],panel[j+4],panel[4*inputs+j+4]);
}

// Two 8-output panels within the same stripe. Each lane owns four K
// channels of one output, ordered as the B operand of m16n8k16.
__device__ inline uint2 pack_eight(const unsigned* panel,int inputs,int i) {
    int lane=i%32, col=(i/(2*inputs))*8+lane/4;
    int j=col*(inputs/2)+((i%(2*inputs))/32)*8+lane%4;
    return make_uint2(panel[j],panel[j+4]);
}

// Transform one disjoint 16-feature panel in place at load time.
// Each lane then reads a complete MMA A fragment with one aligned load.
__global__ void pack_projection(uint4* w,int inputs,bool eight=false) {
    extern __shared__ uint4 packed_panel[];
    auto panel=reinterpret_cast<const unsigned*>(packed_panel);
    auto dst=w+blockIdx.x*(2*inputs);
    for (int i=threadIdx.x;i<2*inputs;i+=blockDim.x)
        packed_panel[i]=dst[i];
    __syncthreads();
    if (eight) {
        for (int i=threadIdx.x;i<4*inputs;i+=blockDim.x)
            reinterpret_cast<uint2*>(dst)[i]=pack_eight(panel,inputs,i);
    } else {
        for (int i=threadIdx.x;i<2*inputs;i+=blockDim.x)
            dst[i]=pack_fragment(panel,inputs,i);
    }
}

// Panel reads can span many blocks. Use a disjoint temporary destination
// until the entire stripe has been read, then copy back on the same stream.
__global__ void pack_projection_wide(const uint4* w,uint4* dst,int inputs,bool eight=false) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=2*inputs) return;
    int offset=blockIdx.y*(2*inputs);
    auto panel=reinterpret_cast<const unsigned*>(w+offset);
    if (eight) {
        auto out=reinterpret_cast<uint2*>(dst+offset);
        out[i]=pack_eight(panel,inputs,i);
        out[i+2*inputs]=pack_eight(panel,inputs,i+2*inputs);
    } else dst[offset+i]=pack_fragment(panel,inputs,i);
}

// Restore the canonical BF16 matrix in a caller-owned prefill buffer.
// Each warp reads one 16x16 fragment. The padded tile joins those fragments
// into aligned row stores without converting any floating point values.
template<bool Eight>
__global__ void restore_projection(const B* packed,B* rows,int inputs) {
    __shared__ unsigned tile[16][68];
    unsigned tid=threadIdx.x, lane=tid%32, warp=tid/32;
    unsigned base=blockIdx.x*128;
    if (base+warp*16<inputs) {
        size_t offset=size_t(blockIdx.y)*2*inputs+blockIdx.x*256+tid;
        uint4 v;
        if constexpr (Eight) {
            auto src=reinterpret_cast<const uint2*>(packed)+offset+size_t(blockIdx.y)*2*inputs;
            auto lo=src[0], hi=src[2*inputs];
            v=make_uint4(lo.x,hi.x,lo.y,hi.y);
        } else v=reinterpret_cast<const uint4*>(packed)[offset];
        unsigned col=warp*8+lane%4, row=lane/4;
        tile[row][col]=v.x;
        tile[row+8][col]=v.y;
        tile[row][col+4]=v.z;
        tile[row+8][col+4]=v.w;
    }
    __syncthreads();
    unsigned col=(tid%16)*8;
    if (base+col<inputs) {
        auto src=&tile[tid/16][col/2];
        auto dst=rows+(size_t(blockIdx.y)*16+tid/16)*inputs+base+col;
        *reinterpret_cast<uint4*>(dst)=make_uint4(src[0],src[1],src[2],src[3]);
    }
}

// Inverse of pack_projection for row gathers. A lane owns two adjacent
// features in each half of the tile and both rows separated by eight.
__device__ inline B lookup(const B* table,unsigned row,unsigned feature,unsigned inputs,bool packed) {
    if (!packed) return table[row*inputs+feature];
    unsigned panel=(row/16)*16*inputs+(feature/16)*256;
    unsigned lane=(row%8)*4+(feature%8)/2;
    unsigned element=(feature/8%2)*4+(row/8%2)*2+feature%2;
    return table[panel+lane*8+element];
}

template<bool Packed,bool Eight=false>
__device__ inline muxrt::cuda::bf16_detail::A fragment(const B* w,int panel,int inputs,int j) {
    if constexpr (Eight) {
        auto ptr=reinterpret_cast<const uint2*>(w)+panel*(4*inputs)+(j/8)*32+threadIdx.x;
        uint2 lo=*ptr, hi=ptr[2*inputs];
        return {{lo.x,hi.x,lo.y,hi.y}};
    } else if constexpr (Packed) {
        auto a=reinterpret_cast<const uint4*>(w)[panel*(2*inputs)+(j/8)*32+threadIdx.x];
        return {{a.x,a.y,a.z,a.w}};
    } else {
        auto t=reinterpret_cast<const unsigned*>(w+(panel*16+threadIdx.x/4)*inputs)+j;
        return {{t[0],t[4*inputs],t[4],t[4*inputs+4]}};
    }
}

struct ContiguousRows {
    const B* x;
    B* y;
    __device__ const B* input(int row,int k) const {return x+row*k;}
    __device__ B* output(int row,int n) const {return y+row*n;}
};

// Pass row addresses as kernel parameters. No device scratch, gather kernel
// or retained host pointers. A tile may straddle multiple requests.
struct ScatteredRows {
    static constexpr int requests=8, per_request=8;
    const B* x[requests*per_request];
    B* y[requests*per_request];
    __device__ const B* input(int row,int) const {return x[row];}
    __device__ B* output(int row,int) const {return y[row];}
};

// A warp projects up to eight input rows onto sixteen output features.
// Use the same FP32 accumulation order for prefill tails and single-row decode.
template<int Tiles,bool Packed,bool Eight,int Warps=1,class Rows>
__device__ inline void project_tile(const Rows& binding,const B* w,int inputs,int outputs,int rows,int first_panel=0) {
    using namespace muxrt::cuda::bf16_detail;
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    int panel=blockIdx.x*Warps-first_panel+(Warps==1 ? 0 : threadIdx.y);
    int col=panel*16+group, row=blockIdx.y*8+group;
    auto activation=reinterpret_cast<const unsigned*>(binding.input(row<rows ? row : 0,inputs));
    F sum{};
    // Issue independent loads ahead of the serial MMA chain. Keep
    // reduction order fixed regardless of the chosen load group.
    for (int base=0;base<inputs/2;base+=Tiles*8) {
        #pragma unroll
        for (int tile=0;tile<Tiles;++tile) {
            int j=base+tile*8+pair;
            A a=fragment<Packed,Eight>(w,panel,inputs,j);
            R b{{activation[j],activation[j+4]}};
            dot(sum,a,b);
        }
    }
    for (int i=0;i<2;++i) {
        int r=blockIdx.y*8+pair*2+i;
        if (r<rows) {
            auto out=binding.output(r,outputs)+col;
            out[0]=B(sum.x[i]);
            out[8]=B(sum.x[i+2]);
        }
    }
}

template<int Tiles,bool Packed,class Rows>
__global__ void tiled_projection(const __grid_constant__ Rows binding,const B* w,int inputs,int outputs,int rows) {
    project_tile<Tiles,Packed,false>(binding,w,inputs,outputs,rows);
}

template<int Tiles>
__global__ void narrow_prompt(const __grid_constant__ ContiguousRows binding,const B* w,int inputs,int outputs,int rows) {
    project_tile<Tiles,true,true>(binding,w,inputs,outputs,rows);
}

// Two warps share the same eight activation rows, each writing a distinct
// 16-column panel. The packed layout requires a multiple of 32 columns.
template<int Tiles>
__global__ void paired_prompt(const __grid_constant__ ContiguousRows binding,const B* w,int inputs,int outputs,int rows) {
    project_tile<Tiles,true,true,2>(binding,w,inputs,outputs,rows);
}

// Split along the column grid. Each branch retains its own row stride,
// so downstream consumers read compact matrices without a copy.
template<int Tiles,int Warps>
__global__ void parallel_prompt(const B* x,const B* left,const B* right,B* y,int k,int a,int b,int rows) {
    bool second=blockIdx.x>=a/(16*Warps);
    ContiguousRows plane{x,second ? y+size_t(rows)*a : y};
    project_tile<Tiles,true,true,Warps>(plane,second ? right : left,k,second ? b : a,rows,second ? a/16 : 0);
}

// Decode with twice as many independent warps on small grids. Exchanging
// MMA operands leaves K traversal and the FP32 accumulation order intact.
template<int Tiles>
__device__ __forceinline__ void narrow_tile(const B* x,const uint2* w,B* y,int inputs,int panel) {
    using namespace muxrt::cuda::bf16_detail;
    int pair=threadIdx.x%4;
    // The long load groups are only instantiated for one complete K pass.
    if constexpr (Tiles==32 || Tiles==36) inputs=Tiles*16;
    auto activation=reinterpret_cast<const unsigned*>(x);
    F sum{};
    for (int base=0;base<inputs/2;base+=Tiles*8) {
        #pragma unroll
        for (int t=0;t<Tiles;++t) {
            int j=base+t*8+pair;
            auto v=w[panel*(2*inputs)+(j/8)*32+threadIdx.x];
            unsigned a=activation[j], b=activation[j+4];
            dot(sum,{{a,a,b,b}},{{v.x,v.y}});
        }
    }
    if (threadIdx.x<4) {
        int col=panel*8+2*pair;
        y[col]=B(sum.x[0]);
        y[col+1]=B(sum.x[1]);
    }
}

template<int Tiles>
__global__ void narrow_projection(const B* x,const uint2* w,B* y,int inputs) {
    narrow_tile<Tiles>(x,w,y,inputs,blockIdx.x);
}

// Two independent projections share an input row. Keep each weight panel
// in its own allocation and place the results in adjacent output planes.
template<int Tiles>
__global__ void parallel_projection(const B* x,const B* left,const B* right,B* y,int k,int split) {
    int panel=blockIdx.x;
    bool second=panel>=split;
    auto* w=reinterpret_cast<const uint2*>(second ? right : left);
    narrow_tile<Tiles>(x,w,second ? y+split*8 : y,k,second ? panel-split : panel);
}

// A block reads exactly one layout. Use the original branch-local
// panel numbering and output strides, even when the narrow plane comes first.
template<bool Decode>
__global__ void mixed_projection(const B* x,const B* wide,const B* narrow,B* y_wide,B* y_narrow,
                                 int k,int a,int b,int rows) {
    int split=a/16;
    if (blockIdx.x<split) {
        project_tile<Decode ? 16 : 8,true,false>(ContiguousRows{x,y_wide},wide,k,a,rows);
    } else if constexpr (Decode) {
        narrow_tile<4>(x,reinterpret_cast<const uint2*>(narrow),y_narrow,k,blockIdx.x-split);
    } else {
        project_tile<16,true,true>(ContiguousRows{x,y_narrow},narrow,k,b,rows,split);
    }
}

// Reuse each weight fragment across four or eight groups of eight prompt rows,
// and each activation fragment across two groups of sixteen output features.
// Each accumulator follows tiled_projection's original K order.
template<bool Packed,int Groups,bool Eight,bool ColumnFirst=false>
__device__ inline void project_block(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    using namespace muxrt::cuda::bf16_detail;
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    int panel=ColumnFirst ? blockIdx.y : blockIdx.x;
    int col=panel*32+group, row=(ColumnFirst ? blockIdx.x : blockIdx.y)*(8*Groups);
    const unsigned* activation[Groups];
    #pragma unroll
    for (int r=0;r<Groups;++r) {
        int i=row+8*r+group;
        activation[r]=reinterpret_cast<const unsigned*>(x+(i<rows ? i : 0)*inputs);
    }
    F sum[2][Groups]{};
    constexpr int depth=Groups==8 ? 1 : 2;
    #pragma unroll depth
    for (int j=pair;j<inputs/2;j+=8) {
        R b[Groups];
        #pragma unroll
        for (int r=0;r<Groups;++r) b[r]={{activation[r][j],activation[r][j+4]}};
        #pragma unroll
        for (int c=0;c<2;++c) {
            A a=fragment<Packed,Eight>(w,panel*2+c,inputs,j);
            #pragma unroll
            for (int r=0;r<Groups;++r) dot(sum[c][r],a,b[r]);
        }
    }
    #pragma unroll
    for (int r=0;r<Groups;++r) {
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

template<bool Packed,int Groups>
__global__ void block_projection(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    project_block<Packed,Groups,false>(x,w,y,inputs,outputs,rows);
}

template<int Groups>
__global__ void narrow_block(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    project_block<true,Groups,true>(x,w,y,inputs,outputs,rows);
}

// Adjacent blocks consume the same packed weight panel across prompt
// rows. The lane mapping, reduction order and output strides are unchanged.
template<int Groups>
__global__ void column_block(const B* x,const B* w,B* y,int inputs,int outputs,int rows) {
    project_block<true,Groups,true,true>(x,w,y,inputs,outputs,rows);
}

// Return the specialization that was actually launched. No string
// formatting or shape selection is repeated on the observation path.
struct Dispatch {
    const char* name;
    int tiles=0, groups=0;
};

template<int Tiles,bool Packed,class Rows>
static Dispatch tiled(const Rows& binding,const B* w,int k,int n,int rows) {
    tiled_projection<Tiles,Packed><<<dim3(n/16,(rows+7)/8),32>>>(binding,w,k,n,rows);
    return {"tiled_projection",Tiles};
}

// Candidate zero is always the device preference. With few independent
// panels, issue more loads per warp. For large grids, reuse each weight
// across more rows only if enough blocks remain to cover the device.
struct GridPolicy {
    int multiprocessors=0;
    bool eight_outputs(int k,int n) const {
        // Short reductions can use another wave of panels before the
        // extra warps of the eight-output layout outweigh their benefit.
        return k>=512 && (k%256==0 || k%192==0) && n%32==0 && n/16<=(k<768 ? 3 : 2)*multiprocessors;
    }
    // With few independent warps, issue more loads ahead of each MMA
    // dependency chain. Only unroll complete groups of 16 input features.
    int prompt_alternate(int rows,int k,int n) const {
        if (rows>1 && rows<32 && ((rows+7)/8)*(n/16)<=4*multiprocessors) {
            if (k%384==0) return 24;
            if (k%512==0) return 32;
        }
        return 0;
    }
    // Expose a second legal load depth for long paired tiles. Preserve
    // complete MMA groups so each candidate traverses K in the same order.
    static int paired_alternate(int rows,int k,int n) {
        if (rows<96 || n%32 || k%256) return 0;
        if (k%192==0) return 12;
        return k>=1024 ? 8 : 0;
    }
    // Only complete K reductions have a third single-row candidate.
    // Keep depth 32 calibration-only: it regressed on some output grids.
    static int eight_candidates(int rows,int k,int n) {
        if (rows==1) return k==32*16 || k==36*16 ? 3 : 2;
        return paired_alternate(rows,k,n) ? 3 : 2;
    }
    int decode_depth(int k,int n,int index) const {
        if (index==1) return k%256==0 ? 16 : 12;
        // With many independent warps, keep the short loop by default.
        if (k==36*16 && (n/8<=4*multiprocessors)==(index==0)) return 36;
        if (k==32*16 && index==2) return 32;
        return 4;
    }
    int paired_depth(int rows,int k,int n,int index) const {
        int other=paired_alternate(rows,k,n);
        int regular=k%256==0 ? 16 : 12;
        if (!other) return regular;
        // With up to eight blocks per SM a 12-tile group leaves more
        // independent warps available. Depth 8 requires measured selection.
        int blocks=((rows+7)/8)*(n/32);
        bool prefer=other==12 && blocks<=8*multiprocessors;
        return prefer!=(index==2) ? other : regular;
    }
    // Compare the grid for eight-row tiles to the available SMs. Larger
    // tiles reuse both gate panels but reduce the number of independent warps.
    int gate_groups(int rows,int n,int index) const {
        int blocks=((rows+7)/8)*(n/16);
        int first=blocks<=22*multiprocessors ? 0 : blocks<=44*multiprocessors ? 1 : 2;
        return 1<<((first+index)%3);
    }
    static int candidates(int rows,int k,int n) {
        return (rows==1 && k%256==0) || (rows>=64 && n%32==0) ? 3 : 2;
    }
    int variant(int rows,int k,int n,int index) const {
        if (!multiprocessors || index==1 || candidates(rows,k,n)!=3) return index;
        bool prefer=rows==1 ? n/16<=4*multiprocessors :
            rows%64==0 && (rows/64)*(n/32)>=12*multiprocessors;
        return prefer ? 2-index : index;
    }
};

static bool launch_parallel(ContiguousRows binding,const B* left,const B* right,int k,int a,int b,GridPolicy grid) {
    if (a<=0 || b<=0 || a%32 || b%32 || k<512 || (k%192 && k%256)) return false;
    const int depth=grid.decode_depth(k,a,0);
    if (depth!=grid.decode_depth(k,b,0)) return false;
    auto kernel=depth==36 ? parallel_projection<36> : parallel_projection<4>;
    kernel<<<(a+b)/8,32>>>(binding.x,left,right,binding.y,k,a/8);
    return true;
}

static bool prompt_tiles(int rows,int n) {
    return rows<32 || ((rows+31)/32)*(n/32)<256;
}

static Dispatch launch_mixed(ContiguousRows binding,const B* left,const B* right,int k,int n,int m,
                             int rows,bool narrow_first,GridPolicy grid) {
    int a=narrow_first ? m : n, b=narrow_first ? n : m;
    // Restrict the wide side to grids that use the 16-tile decode kernel.
    // Larger prompt tiles or two-warp dispatches retain separate launches.
    if (k<768 || k%256 || a<=0 || b<=0 || a%32 || grid.eight_outputs(k,a) || !grid.eight_outputs(k,b)
        || grid.variant(1,k,a,0)!=2 || rows<1 || rows>=96 || !prompt_tiles(rows,a) || !prompt_tiles(rows,b))
        return {};
    auto* second=binding.y+size_t(rows)*n;
    auto kernel=rows==1 ? mixed_projection<true> : mixed_projection<false>;
    kernel<<<dim3(a/16+b/(rows==1 ? 8 : 16),(rows+7)/8),32>>>(
        binding.x,narrow_first ? right : left,narrow_first ? left : right,
        narrow_first ? second : binding.y,narrow_first ? binding.y : second,k,a,b,rows);
    return {"mixed_projection"};
}

static Dispatch launch_parallel_prompt(ContiguousRows binding,const B* left,const B* right,
                                       int k,int a,int b,int rows,GridPolicy grid) {
    if (rows<2 || a<=0 || b<=0 || !grid.eight_outputs(k,a) || !grid.eight_outputs(k,b) ||
        !prompt_tiles(rows,a) || !prompt_tiles(rows,b)) return {};
    int depth=k%256==0 ? 16 : 12;
    if (rows>=96) {
        depth=grid.paired_depth(rows,k,a,0);
        if (depth!=grid.paired_depth(rows,k,b,0)) return {};
        auto kernel=depth==16 ? parallel_prompt<16,2> : parallel_prompt<12,2>;
        kernel<<<dim3((a+b)/32,(rows+7)/8),dim3(32,2)>>>(binding.x,left,right,binding.y,k,a,b,rows);
    } else {
        auto kernel=depth==16 ? parallel_prompt<16,1> : parallel_prompt<12,1>;
        kernel<<<dim3((a+b)/16,(rows+7)/8),32>>>(binding.x,left,right,binding.y,k,a,b,rows);
    }
    return {"parallel_prompt",depth};
}

static Dispatch launch_eight(ContiguousRows binding,const B* w,int k,int n,int rows,int index,GridPolicy grid) {
    if (rows==1) {
        int depth=grid.decode_depth(k,n,index);
        auto kernel=depth==4 ? narrow_projection<4> : depth==12 ? narrow_projection<12> :
                    depth==16 ? narrow_projection<16> : depth==32 ? narrow_projection<32> : narrow_projection<36>;
        kernel<<<n/8,32>>>(binding.x,reinterpret_cast<const uint2*>(w),binding.y,k);
        return {"narrow_projection",depth};
    }
    bool small=prompt_tiles(rows,n);
    int alternate=index ? grid.prompt_alternate(rows,k,n) : 0;
    if (index==2 || alternate || small != (index!=0)) {
        int depth=alternate ? alternate : k%256==0 ? 16 : 12;
        if (rows>=96 && n%32==0) {
            depth=grid.paired_depth(rows,k,n,index);
            auto kernel=depth==16 ? paired_prompt<16> : depth==12 ? paired_prompt<12> : paired_prompt<8>;
            kernel<<<dim3(n/32,(rows+7)/8),dim3(32,2)>>>(binding,w,k,n,rows);
            return {"paired_prompt",depth};
        }
        auto kernel=depth==32 ? narrow_prompt<32> : depth==24 ? narrow_prompt<24> :
                    depth==16 ? narrow_prompt<16> : narrow_prompt<12>;
        kernel<<<dim3(n/16,(rows+7)/8),32>>>(binding,w,k,n,rows);
        return {"narrow_prompt",depth};
    }
    bool large=rows>=64 && grid.variant(rows,k,n,0)==2;
    int groups=large ? 8 : 4;
    // Use panel locality with at least 16 row tiles and a 192 KiB or
    // larger weight panel. Grid Y now indexes 32-output panels.
    if (!large && rows>15*32 && k>=3072 && n/32<=65535) {
        column_block<4><<<dim3((rows+31)/32,n/32),32>>>(binding.x,w,binding.y,k,n,rows);
        return {"column_block",0,4};
    }
    auto kernel=large ? narrow_block<8> : narrow_block<4>;
    kernel<<<dim3(n/32,(rows+groups*8-1)/(groups*8)),32>>>(binding.x,w,binding.y,k,n,rows);
    return {"narrow_block",0,groups};
}

template<bool Packed,class Rows>
static Dispatch launch_projection(const Rows& binding,const B* w,int k,int n,int rows,
                                  int index=0,GridPolicy grid={}) {
    if constexpr (std::is_same_v<Rows,ContiguousRows>) {
        int variant=grid.variant(rows,k,n,index);
        if constexpr (Packed) {
            if (variant==2) {
                if (rows==1) return tiled<16,true>(binding,w,k,n,rows);
                block_projection<true,8><<<dim3(n/32,(rows+63)/64),32>>>(binding.x,w,binding.y,k,n,rows);
                return {"block_projection",0,8};
            }
        }
        bool alternate=variant==1;
        if (alternate && rows==1 && k%64==0) {
            if (k%192==0 || k%128==0) return tiled<4,Packed>(binding,w,k,n,rows);
            return tiled<1,Packed>(binding,w,k,n,rows);
        }
        if (rows>=32 && n%32==0 && (((rows+31)/32*(n/32)>=256) != alternate)) {
            block_projection<Packed,4><<<dim3(n/32,(rows+31)/32),32>>>(binding.x,w,binding.y,k,n,rows);
            return {"block_projection",0,4};
        }
    }
    if (k%192==0 && rows==1) return tiled<12,Packed>(binding,w,k,n,rows);
    if (k%128==0) return tiled<8,Packed>(binding,w,k,n,rows);
    if (k%64==0) return tiled<4,Packed>(binding,w,k,n,rows);
    return tiled<1,Packed>(binding,w,k,n,rows);
}

// Two independent packed weight panels consume the same activation tile.
// Round at both linear outputs and after SiLU, just as in the original DAG.
__device__ inline B gated_product(float gate,float up) {
    float g=float(B(gate));
    return B(float(B(g/(1.f+expf(-g))))*float(B(up)));
}

template<int Groups,int Tiles,class Rows>
__global__ void gated_projection(const __grid_constant__ Rows binding,const B* gate,const B* up,
                                  int inputs,int outputs,int rows) {
    using namespace muxrt::cuda::bf16_detail;
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    int col=blockIdx.x*16+group, row=blockIdx.y*8*Groups;
    const unsigned* activation[Groups];
    F left[Groups]{},right[Groups]{};
    #pragma unroll
    for (int r=0;r<Groups;++r) {
        int i=row+8*r+group;
        activation[r]=reinterpret_cast<const unsigned*>(binding.input(i<rows ? i : 0,inputs));
    }
    for (int base=0;base<inputs/2;base+=Tiles*8) {
        #pragma unroll
        for (int t=0;t<Tiles;++t) {
            int j=base+t*8+pair;
            A a=fragment<true>(gate,blockIdx.x,inputs,j);
            A b=fragment<true>(up,blockIdx.x,inputs,j);
            #pragma unroll
            for (int r=0;r<Groups;++r) {
                R x{{activation[r][j],activation[r][j+4]}};
                dot(left[r],a,x);
                dot(right[r],b,x);
            }
        }
    }
    #pragma unroll
    for (int r=0;r<Groups;++r) {
        #pragma unroll
        for (int i=0;i<2;++i) {
            int dest=row+8*r+pair*2+i;
            if (dest>=rows) continue;
            auto out=binding.output(dest,outputs)+col;
            out[0]=gated_product(left[r].x[i],right[r].x[i]);
            out[8]=gated_product(left[r].x[i+2],right[r].x[i+2]);
        }
    }
}

template<int Groups,int Tiles,class Rows>
static Dispatch gate_tile(const Rows& binding,const B* gate,const B* up,int k,int n,int rows) {
    constexpr int height=8*Groups;
    gated_projection<Groups,Tiles><<<dim3(n/16,(rows+height-1)/height),32>>>(binding,gate,up,k,n,rows);
    return {"gated_projection",Tiles,Groups};
}

// One warp per weight panel. Only the two fragments for output row zero
// cross the warp boundary. K order and both BF16 roundings stay unchanged.
template<int Tiles>
__global__ void split_gate(const B* x,const B* gate,const B* up,B* y,int inputs) {
    using namespace muxrt::cuda::bf16_detail;
    __shared__ float right[16];
    int group=threadIdx.x/4, pair=threadIdx.x%4;
    const auto* activation=reinterpret_cast<const unsigned*>(x);
    const auto* weight=threadIdx.y ? up : gate;
    F sum{};
    for (int base=0;base<inputs/2;base+=Tiles*8) {
        #pragma unroll
        for (int t=0;t<Tiles;++t) {
            int j=base+t*8+pair;
            A a=fragment<true>(weight,blockIdx.x,inputs,j);
            R b{{activation[j],activation[j+4]}};
            dot(sum,a,b);
        }
    }
    if (threadIdx.y && !pair) {
        right[group]=sum.x[0];
        right[group+8]=sum.x[2];
    }
    __syncthreads();
    if (!threadIdx.y && !pair) {
        int col=blockIdx.x*16+group;
        y[col]=gated_product(sum.x[0],right[group]);
        y[col+8]=gated_product(sum.x[2],right[group+8]);
    }
}

template<class Rows>
static Dispatch launch_gate(const Rows& binding,const B* gate,const B* up,int k,int n,int rows,
                            int index=0,GridPolicy grid={}) {
    if constexpr (std::is_same_v<Rows,ContiguousRows>) {
        if (index && rows==1 && k%64==0) {
            split_gate<4><<<n/16,dim3(32,2)>>>(binding.x,gate,up,binding.y,k);
            return {"split_gate",4};
        }
        if (rows>=32 && k%64==0) {
            switch (grid.gate_groups(rows,n,index)) {
                case 1: return gate_tile<1,4>(binding,gate,up,k,n,rows);
                case 2: return gate_tile<2,2>(binding,gate,up,k,n,rows);
            }
        }
    }
    if (rows>=32 && k%96==0) return gate_tile<4,6>(binding,gate,up,k,n,rows);
    if (rows>=32 && k%64==0) return gate_tile<4,4>(binding,gate,up,k,n,rows);
    if (k%64==0) return gate_tile<1,4>(binding,gate,up,k,n,rows);
    return gate_tile<1,1>(binding,gate,up,k,n,rows);
}

} // namespace muxrt::cuda::projection
