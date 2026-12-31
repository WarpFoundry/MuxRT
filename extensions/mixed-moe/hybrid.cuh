#pragma once
#include "sequence.cuh"
#include "lookup.hpp"

namespace mixed_moe {
// Attention and expert dispatch alternate on one stream. The expert
// outputs and updates are dead until the entire layer has been routed.
struct Work {
    const unsigned capacity;
    B *norm,*mixed,*temp,*gated,*context,*bottleneck,*recurrent;
    float *first,*second,*third,*scratch,*result,*gains;
    Work(float* slab,float* updates,unsigned rows)
        : capacity(std::min(rows,grid_rows)) {
        static_assert(2*sizeof(B)==sizeof(float));
        // Two 8192-float banks per token in the routed output slab.
        first=slab;
        second=slab+8192*capacity;
        // The mixer consumes a narrow down projection and a full up
        // projection. Norm stays live through the final merge.
        bottleneck=reinterpret_cast<B*>(first+256*capacity);
        norm=reinterpret_cast<B*>(first+4096*capacity);
        // Attention consumes QKV before writing its result. Convolution
        // reuses the first bank after the cast. Full attention needs Q
        // until the end, so its context follows K in the second bank.
        gated=reinterpret_cast<B*>(first);
        recurrent=norm;
        context=reinterpret_cast<B*>(second+1024*capacity);
        result=first;
        // Input rounding finishes before the cast and query rotation.
        // Their output is dead before the final rounding pass.
        scratch=second+4096*capacity;
        temp=reinterpret_cast<B*>(scratch);
        // 1024 floats of BF16 input, 512 floats of V (or rates and
        // biases) and four injection gains fit in the update buffer.
        mixed=reinterpret_cast<B*>(updates);
        third=updates+1024*capacity;
        gains=updates+1536*capacity;
    }
};
struct Loader {
    const Layout& layout;
    Upload& store;
    Projection mx(const std::string& name,unsigned rows,unsigned cols) {
        return store.mixed(layout.matrix(name+".weight"),rows,cols,Encoding::MXFP8);
    }
    Projection dense(const std::string& name,unsigned rows,unsigned cols) {
        return store.dense(layout.tensor(name+".weight"),rows,cols);
    }
    template<class T> const T* param(const std::string& key,std::vector<size_t> shape) {
        return store.parameter<T>(layout.tensor(key),shape);
    }
};

#ifdef MUXRT_EXPERIMENTAL_MATRIX
#include "matrix/norm.cuh"
#include "matrix/partition.cuh"
#include "matrix/mixer.cuh"
#endif
struct Mixer {
    void prefill(Work& w,const B* state,unsigned rows,unsigned first,unsigned grant,
                 B* mixed=nullptr,float* gains=nullptr) const {
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (!uniform_matrix && rows<128) return apply(w,state,rows,mixed,gains);
        paired_norm<<<dim3(4,rows),256>>>(state,norm,w.norm,2048);
        if (uniform_matrix ? rows>1 : grant>128)
            return prefill_mix(down,gate,up,w.norm,w.second,w.bottleneck,gains ? gains : w.gains,
                               mixed ? mixed : w.mixed,rows);
        if constexpr (uniform_matrix) {
            // Each warp owns a separate reduction plane for a single row.
            mixer_planes<true,1><<<dim3(17,1,3),32>>>(down,gate,w.norm,w.second,rows);
            finish_mixer<<<1,256>>>(w.second,w.bottleneck,gains ? gains : w.gains);
        } else {
            matrix<8192,4>(down,w.norm,w.first,rows,first);
            matrix<8192,4>(gate,w.norm,gains ? gains : w.gains,rows,first);
            shrink_gate<<<rows,256>>>(w.first,w.bottleneck,4);
        }
        matrix<256,1>(up,w.bottleneck,w.second,rows);
        merge_groups<<<dim3(8,rows),256>>>(w.norm,w.second,mixed ? mixed : w.mixed,2048,4);
#else
        apply(w,state,rows,mixed,gains);
#endif
    }
    const float* norm;
    Projection down,up,gate;
    Mixer(Loader l,const std::string& p,bool residual=true)
        : norm(l.param<float>(p+"hc_norm.weight",{8192})),
          down(l.dense(p+"input_mix_weight_down",256,8192)),
          up(l.dense(p+"input_mix_weight_up",8192,256)),
          gate(residual ? l.dense(p+"block_inject_weight",4,8192) : Projection{}) {}
    void apply(Work& w,const B* state,unsigned rows=1,B* mixed=nullptr,float* gains=nullptr) const {
        group_norm<<<dim3(4,rows),256>>>(state,norm,w.norm,2048);
        if (gate.values)
            fanout<Encoding::BF16>(w.norm,nullptr,rows,
                {{gate,gains ? gains : w.gains},{down,w.first}});
        else tile_project<Encoding::BF16>(down,w.norm,w.first,nullptr,rows);
        shrink_gate<<<rows,256>>>(w.first,w.bottleneck,4);
        tile_project<Encoding::BF16>(up,w.bottleneck,w.second,nullptr,rows);
        merge_groups<<<dim3(8,rows),256>>>(w.norm,w.second,mixed ? mixed : w.mixed,2048,4);
    }
};

struct RecurrentState {
    Buffer<float> matrix{32*128*128};
    Buffer<B> taps{3*8192};
    void reset() {
        checked(cudaMemsetAsync(matrix.data(),0,32*128*128*sizeof(float)));
        checked(cudaMemsetAsync(taps.data(),0,3*8192*sizeof(B)));
    }
};
struct Delta {
    Projection qkv,z,a,b,out;
    const B *conv,*rate,*bias,*norm;
    Delta(Loader l,const std::string& p)
        : qkv(l.mx(p+"in_proj_qkv",8192,2048)), z(l.mx(p+"in_proj_z",4096,2048)),
          a(l.mx(p+"in_proj_a",32,2048)), b(l.mx(p+"in_proj_b",32,2048)),
          out(l.mx(p+"out_proj",2048,4096)),
          conv(l.param<B>(p+"conv1d.weight",{8192,1,4})), rate(l.param<B>(p+"A_log",{32})),
          bias(l.param<B>(p+"dt_bias",{32})), norm(l.param<B>(p+"norm.weight",{128})) {}
    void apply(Work& w,RecurrentState& state,int pos,unsigned rows=1) const {
        auto rates=w.third;
        auto biases=rates+32*rows;
        fanout<Encoding::MXFP8>(w.mixed,w.scratch,rows,
            {{a,rates},{b,biases},{qkv,w.first},{z,w.second}});
        cast_bf<<<32*rows,256>>>(w.first,w.temp);
        causal_conv<1><<<32,256>>>(state.taps.data(),conv,w.temp,w.gated,pos,8192,rows);
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        recurrent_span(state.matrix.data(),w.gated,rates,biases,rate,bias,norm,
                       w.second,w.recurrent,rows,w.scratch);
#else
        delta_span<<<32,128>>>(state.matrix.data(),w.gated,rates,biases,rate,bias,norm,
                              w.second,w.recurrent,rows);
#endif
        tile_project<Encoding::MXFP8>(out,w.recurrent,w.result,w.scratch,rows);
    }
};
struct KV {
    const bool fp8;
    Buffer<uint8_t> keys,values;
    KV(size_t capacity,bool packed)
        :fp8(packed),keys(capacity*512*(packed?1:2)),values(capacity*512*(packed?1:2)) {}
};
struct Full {
    template<class T> void append(Work& w,KV& state,int pos,unsigned rows,unsigned queries) const {
        auto* keys=reinterpret_cast<T*>(state.keys.data());
        auto* values=reinterpret_cast<T*>(state.values.data());
        rotate_heads<<<dim3(2,rows),256>>>(w.second,k_norm,keys+pos*512,256,pos,1.e7f);
        cast_bf<<<2*rows,256>>>(w.third,values+pos*512);
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (queries>=32)
            span_attention<<<dim3(16,queries),64>>>(w.temp,w.first,keys,values,pos+rows-queries+1,w.context);
        else
#endif
        if (queries)
            attention<<<dim3(16,queries),256>>>(w.temp,w.first,keys,values,pos+rows-queries+1,w.context);
    }
    Projection q,k,v,out;
    const B *q_norm,*k_norm;
    Full(Loader l,const std::string& p)
        : q(l.mx(p+"q_proj",8192,2048)), k(l.mx(p+"k_proj",512,2048)),
          v(l.mx(p+"v_proj",512,2048)), out(l.mx(p+"o_proj",2048,4096)),
          q_norm(l.param<B>(p+"q_norm.weight",{256})), k_norm(l.param<B>(p+"k_norm.weight",{256})) {}
    void apply(Work& w,KV& state,int pos,unsigned rows,unsigned queries) const {
        // Always append the entire span. In the terminal layer only the
        // requested suffix needs a query, attention and output projection.
        unsigned skip=rows-queries;
        if (!skip) {
            fanout<Encoding::MXFP8>(w.mixed,w.scratch,rows,
                {{q,w.first},{k,w.second},{v,w.third}});
        } else {
            fanout<Encoding::MXFP8>(w.mixed,w.scratch,rows,{{k,w.second},{v,w.third}});
#ifdef MUXRT_EXPERIMENTAL_MATRIX
            // The packed K and V input cannot feed the scalar query directly.
            if (queries) tile_project<Encoding::MXFP8>(q,w.mixed+skip*q.cols,w.first,
                                                           w.scratch,queries);
#else
            if (queries) prepared_project<Encoding::MXFP8>(q,w.mixed+skip*q.cols,w.first,
                                                           w.scratch+skip*q.cols,queries);
#endif
        }
        if (queries)
            rotate_heads<<<dim3(16,queries),256>>>(w.first,q_norm,w.temp,512,pos+skip,1.e7f);
        if (state.fp8) append<__nv_fp8_e4m3>(w,state,pos,rows,queries);
        else append<B>(w,state,pos,rows,queries);
        if (queries)
            tile_project<Encoding::MXFP8>(out,w.context,w.result+skip*out.rows,w.scratch,queries);
    }
};

struct PLE {
    Lookup table;
    const B* taps;
    const float *key_norm,*query_norm,*conv_norm;
    Projection key,value;
    PLE(Loader l,const std::string& p,const Json& text)
        : table(l.layout,p+"ple_embedding",text),
          taps(l.param<B>(p+"conv1d.weight",{8192,1,4})),
          key_norm(l.param<float>(p+"norm_key.weight",{8192})),
          query_norm(l.param<float>(p+"norm_query.weight",{8192})),
          conv_norm(l.param<float>(p+"norm_conv.weight",{8192})),
          key(l.dense(p+"key_proj",8192,2048)), value(l.dense(p+"value_proj",2048,2048)) {}
    void apply(Work& w,B* state,B* history,int pos,const Lookup::Batch& batch,size_t row,unsigned rows) {
        const auto available=std::min(batch.weights.size()/1024,batch.scales.size()/128);
        if (!rows || rows>w.capacity || row>available || rows>available-row)
            throw std::out_of_range("invalid lookup payload");
        // Scratch is free until the next MX projection. Upload the two
        // contiguous spans once per tile, with no host repacking.
        auto packed=reinterpret_cast<uint8_t*>(w.scratch);
        auto scales=packed+1024*rows;
        checked(cudaMemcpy(packed,batch.weights.data()+1024*row,1024*rows,cudaMemcpyHostToDevice));
        checked(cudaMemcpy(scales,batch.scales.data()+128*row,128*rows,cudaMemcpyHostToDevice));
        unpack_lookup<<<8*rows,256>>>(packed,scales,table.global_scale(),w.mixed);
        fanout<Encoding::BF16>(w.mixed,nullptr,rows,{{key,w.first},{value,w.second}});
        cast_bf<<<32*rows,256>>>(w.first,w.temp);
        dim3 groups(4,rows);
        group_norm<<<groups,256>>>(w.temp,key_norm,w.norm,2048);
        group_norm<<<groups,256>>>(state,query_norm,w.temp,2048);
        lookup_gate<<<groups,256>>>(w.norm,w.temp,w.second,w.gated);
        group_norm<<<groups,256>>>(w.gated,conv_norm,w.norm,2048);
        causal_conv<3><<<32,256>>>(history,taps,w.norm,w.temp,pos,8192,rows);
        add_lookup<<<32*rows,256>>>(state,w.gated,w.temp);
        checked(cudaGetLastError());
    }
};
} // namespace mixed_moe
