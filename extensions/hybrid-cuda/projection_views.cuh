#pragma once
#include "checkpoint.hpp"
#include "ops.cuh"
#include <muxrt/bf16_rows.cuh>
#include <unordered_map>

namespace hybrid {
namespace codec=muxrt::cuda::bf16_rows;
struct Block {
    bool mixer_matrix,ffn_matrix;
    const B *input,*post,*gate,*up,*down;
    const B *q,*k,*v,*o,*qn,*kn;
    const B *qkv,*z,*a,*b,*conv,*bias;
    const float *log_rate,*scale;
    B *keys,*values,*history;
    B* partial;
    float *state;
};

// The base allocation always supplies GEMM and any unencodable stripes.
// A view is an optional read path, never an alternative numerical plan.
struct ProjectionView {
    size_t layer;
    const B* Block::*weight;
    int rows,depth;
    unsigned tiles() const { return size_t(rows)*depth/codec::tile_elements; }
    size_t bytes() const { return size_t(tiles())*codec::fixed_words*sizeof(unsigned); }
};

struct ProjectionViews {
    struct Tier { std::string id; size_t count; uint64_t extra; };
    std::vector<ProjectionView> views;
    std::vector<Tier> tiers;

    explicit ProjectionViews(const Checkpoint& cp) {
        auto& s=cp.shape;
        size_t bytes=cp.bytes;
        const auto base=CudaFixedPool::resident_mib(bytes);
        auto add=[&](ProjectionView v) {
            // The shared row encoder uses 32-bit element and word offsets.
            if(!stream_projection(1,v.rows,v.depth) || size_t(v.rows)*v.depth>UINT32_MAX) return;
            bytes+=v.bytes()+256;
            views.push_back(v);
        };
        auto offer=[&] {
            auto extra=CudaFixedPool::resident_mib(bytes)-base;
            if(extra && (tiers.empty() || extra>tiers.back().extra))
                tiers.push_back({"bf16-layers-"+std::to_string(views.size()),views.size(),extra});
        };
        // The tied projection lives in the base allocation. Only layer
        // matrices need separate views alongside their GEMM operands.
        for(size_t i=0;i<s.recurrent.size();++i) {
            add({i,&Block::gate,2*s.inner,s.hidden});
            add({i,&Block::down,s.hidden,s.inner});
            if(s.recurrent[i]) {
                if(s.channels%16==0) {
                    if(s.key_heads==s.channels)
                        add({i,&Block::qkv,s.packed()+s.v()+2*s.channels,s.hidden});
                    else {
                        add({i,&Block::qkv,s.packed(),s.hidden});
                        add({i,&Block::z,s.v(),s.hidden});
                    }
                }
                add({i,&Block::o,s.hidden,s.v()});
            } else {
                add({i,&Block::q,2*s.q()+2*s.k(),s.hidden});
                add({i,&Block::o,s.hidden,s.q()});
            }
            offer();
        }
    }
    void advertise(Json& target,size_t saved_bytes) const {
        // Only these SM120 layouts are guaranteed to use the packed table.
        // Credit whole MiB, leaving the portable base budget untouched.
        const uint64_t saved=saved_bytes/(1u<<20);
        for(size_t i=0;i<tiers.size();++i) {
            auto& t=tiers[i];
            // The host requires positive, strictly increasing increments.
            // Collapse all offers that fit under the first MiB to the largest.
            if(i+1<tiers.size() && tiers[i+1].extra<=saved+1) continue;
            uint64_t extra=t.extra>saved ? t.extra-saved : 1;
            target["worker_options"]["muxrt_resident_layouts"].push_back(
                {{"id",t.id},{"extra_mib",extra},{"requires",{"sm_120"}}});
        }
    }
    size_t selected(const Json& options) const {
        if(!options.contains("muxrt_resident_layout")) return 0;
        for(auto& t:tiers)
            if(options.at("muxrt_resident_layout")==t.id) return t.count;
        throw std::runtime_error("unknown projection layout");
    }
};

// Read eight original BF16 values per lane, retaining both the FP32
// accumulation order and warp reduction of stream_row.
template<bool Standalone=false>
__global__ void cached_row(const unsigned* codes,const B* w,const B* x,B* y,int k) {
    const int col=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    const int steps=k/256;
    const unsigned tiles=gridDim.x*4*steps;
    float acc=0;
    #pragma unroll 2
    for(int step=0;step<steps;++step) {
        unsigned a[4];
        unsigned tile=col*steps+step;
        if constexpr(Standalone) codec::load_tile<true>(codes,tiles,tile,a);
        else {
            auto p=codes+tile*codec::payload_words+lane;
            a[0]=__ldcs(p);
            a[1]=__ldcs(p+32);
            a[2]=__ldcs(p+64);
            unsigned meta=codes[tiles*codec::payload_words+tile];
            if(meta==~0u) {
                const B* src=w+size_t(col)*k+step*256+lane;
                a[3]=unsigned(__bfloat16_as_ushort(src[192]))|(unsigned(__bfloat16_as_ushort(src[224]))<<16);
            } else codec::expand<true>(a,meta);
        }
        #pragma unroll
        for(int j=0;j<4;++j) {
            const B* v=x+step*256+lane+j*64;
            acc=__fmaf_rn(__uint_as_float(a[j]<<16),float(v[0]),acc);
            acc=__fmaf_rn(__uint_as_float(a[j]&0xffff0000),float(v[32]),acc);
        }
    }
    acc=sum(acc);
    if(!lane)y[col]=B(acc);
}

// Upload whole tiles from token scratch. Every escape consumes one slot
// after the metadata. Reject spills beyond the inspected capacity.
__global__ void encode_chunk(const B* src,unsigned* dst,unsigned tiles,
                             unsigned first,unsigned* used,unsigned capacity) {
    codec::encode_tile<32,true,true>(src,dst,tiles,codec::tile_elements,used,capacity,first);
}

struct TiedRows {
    static size_t sm120_bytes(const Checkpoint& cp) {
        return stream_projection(1,cp.shape.vocab,cp.shape.hidden)
            ? storage(cp.embedding) : cp.embedding.bytes;
    }
    const unsigned* codes=nullptr;
    unsigned tiles=0;

    static size_t storage(const Tensor& tensor) {
        if(tensor.bytes%(4*codec::tile_elements*sizeof(B)) || tensor.bytes/sizeof(B)>UINT32_MAX)
            return tensor.bytes;
        std::ifstream file(tensor.file,std::ios::binary);
        file.seekg(tensor.offset);
        codec::RowLayout layout(codec::tile_elements,32);
        return std::min(tensor.bytes,layout.packed_bytes(file,tensor.bytes));
    }
    template<class Check>
    bool load(const Tensor& tensor,unsigned* dst,size_t reserved,B* scratch,size_t elements,
              unsigned* counter,std::vector<char>& buffer,Check check) {
        constexpr size_t tile_bytes=codec::tile_elements*sizeof(B);
        size_t chunk=std::min(buffer.size(),elements*sizeof(B))/(4*tile_bytes)*(4*tile_bytes);
        if(!chunk || tensor.bytes%(4*tile_bytes) || tensor.bytes/sizeof(B)>UINT32_MAX) return false;
        unsigned count=tensor.bytes/tile_bytes;
        if(reserved/sizeof(unsigned)<size_t(count)*codec::fixed_words || reserved>tensor.bytes)
            return false;
        unsigned capacity=(reserved/sizeof(unsigned)-size_t(count)*codec::fixed_words)/codec::spill_words;
        std::ifstream file(tensor.file,std::ios::binary);
        file.seekg(tensor.offset);
        check(cudaMemsetAsync(counter,0,sizeof(unsigned)));
        for(size_t pos=0;pos<tensor.bytes;pos+=chunk) {
            size_t bytes=std::min(chunk,tensor.bytes-pos);
            require(bool(file.read(buffer.data(),bytes)),"short embedding read");
            check(cudaMemcpy(scratch,buffer.data(),bytes,cudaMemcpyHostToDevice));
            encode_chunk<<<bytes/(4*tile_bytes),128>>>(scratch,dst,count,pos/tile_bytes,counter,capacity);
            check(cudaGetLastError());
        }
        unsigned used;
        check(cudaMemcpy(&used,counter,sizeof(used),cudaMemcpyDeviceToHost));
        if(used>capacity) return false;
        codes=dst;
        tiles=count;
        return true;
    }
};

__device__ int token_at(TokenWindow const& tokens,int row) { return tokens.ids[row]; }
__device__ int token_at(const int* tokens,int row) { return tokens[row]; }

template<class Tokens>
__global__ void gather_tied(Tokens tokens,TiedRows table,B* x,int width) {
    unsigned row=blockIdx.x,steps=width/codec::tile_elements;
    unsigned first=token_at(tokens,row)*steps;
    for(unsigned t=threadIdx.x/32;t<steps;t+=blockDim.x/32) {
        unsigned a[4];
        codec::load_tile(table.codes,table.tiles,first+t,a);
        auto dst=x+size_t(row)*width+t*codec::tile_elements+threadIdx.x%32;
        #pragma unroll
        for(int j=0;j<4;++j) {
            dst[64*j]=__ushort_as_bfloat16(a[j]);
            dst[64*j+32]=__ushort_as_bfloat16(a[j]>>16);
        }
    }
}

class ProjectionCache {
    struct Entry { int rows,depth; unsigned* data; };
    std::unordered_map<const B*,Entry> entries;
public:
    void load(ProgramMemory& pool,const Checkpoint& cp,const Json& options,
              const std::vector<Block>& blocks,bool supported) {
        if(!options.contains("muxrt_resident_layout")) return;
        require(supported,"unsupported projection layout device");
        ProjectionViews plan(cp);
        size_t count=plan.selected(options);
        for(size_t i=0;i<count;++i) {
            auto& v=plan.views[i];
            auto w=blocks.at(v.layer).*v.weight;
            auto dst=static_cast<unsigned*>(pool.take(v.bytes(),"BF16 projection view"));
            codec::encode<32,true><<<v.tiles()/4,128>>>(w,dst,v.tiles(),v.depth);
            auto rc=cudaGetLastError();
            if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
            entries.emplace(w,Entry{v.rows,v.depth,dst});
        }
    }
    bool run(const B* x,const B* w,B* y,int n,int k) const {
        auto it=entries.find(w);
        if(it==entries.end() || it->second.rows!=n || it->second.depth!=k) return false;
        cached_row<<<n/4,dim3(32,4)>>>(it->second.data,w,x,y,k);
        return true;
    }
};
}
