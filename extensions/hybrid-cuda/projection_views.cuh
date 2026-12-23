#pragma once
#include "checkpoint.hpp"
#include "ops.cuh"
#include <muxrt/bf16_rows.cuh>
#include <unordered_map>

namespace hybrid {
namespace codec=muxrt::cuda::bf16_rows;
struct Block {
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
    const B* Block::*weight; // null selects the tied embedding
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
                tiers.push_back({"bf16-rows-"+std::to_string(views.size()),views.size(),extra});
        };
        // Cache the output first, then complete layers. Sibling matrices
        // are grouped exactly as in the one-row project() call.
        add({0,nullptr,s.vocab,s.hidden});
        offer();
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
    void advertise(Json& target) const {
        for(auto& t:tiers)
            target["worker_options"]["muxrt_resident_layouts"].push_back(
                {{"id",t.id},{"extra_mib",t.extra},{"requires",{"sm_120"}}});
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
__global__ void cached_row(const unsigned* codes,const B* w,const B* x,B* y,int k) {
    const int col=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    const int steps=k/256;
    const unsigned tiles=gridDim.x*4*steps;
    float acc=0;
    #pragma unroll 2
    for(int step=0;step<steps;++step) {
        unsigned a[4];
        unsigned tile=col*steps+step;
        auto p=codes+tile*codec::payload_words+lane;
        a[0]=__ldcs(p);
        a[1]=__ldcs(p+32);
        a[2]=__ldcs(p+64);
        unsigned meta=codes[tiles*codec::payload_words+tile];
        if(meta==~0u) {
            const B* src=w+size_t(col)*k+step*256+lane;
            a[3]=unsigned(__bfloat16_as_ushort(src[192]))|(unsigned(__bfloat16_as_ushort(src[224]))<<16);
        } else codec::expand<true>(a,meta);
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

class ProjectionCache {
    struct Entry { int rows,depth; unsigned* data; };
    std::unordered_map<const B*,Entry> entries;
public:
    void load(ProgramMemory& pool,const Checkpoint& cp,const Json& options,
              const B* embedding,const std::vector<Block>& blocks,bool supported) {
        if(!options.contains("muxrt_resident_layout")) return;
        require(supported,"unsupported projection layout device");
        ProjectionViews plan(cp);
        size_t count=plan.selected(options);
        for(size_t i=0;i<count;++i) {
            auto& v=plan.views[i];
            auto w=v.weight ? blocks.at(v.layer).*v.weight : embedding;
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
