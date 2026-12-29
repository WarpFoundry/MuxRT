#pragma once
#include "sequence.cuh"
#include "lookup.hpp"

namespace mixed_moe {
// Adapter for the 4-stream, 2048-wide text checkpoint. The worker shares
// temporary storage across layers, never across simultaneous launches.
struct Work {
    Buffer<B> norm{8192*tile_rows}, mixed{2048*tile_rows}, temp{8192*tile_rows},
              gated{8192*tile_rows}, context{4096*tile_rows};
    Buffer<float> first{8192*tile_rows}, second{8192*tile_rows}, third{8192*tile_rows},
                  scratch{8192*tile_rows}, result{2048*tile_rows}, gains{4*tile_rows};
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

struct Mixer {
    const float* norm;
    Projection down,up,gate;
    Mixer(Loader l,const std::string& p,bool residual=true)
        : norm(l.param<float>(p+"hc_norm.weight",{8192})),
          down(l.dense(p+"input_mix_weight_down",256,8192)),
          up(l.dense(p+"input_mix_weight_up",8192,256)),
          gate(residual ? l.dense(p+"block_inject_weight",4,8192) : Projection{}) {}
    void apply(Work& w,const B* state,unsigned rows=1,B* mixed=nullptr,float* gains=nullptr) const {
        group_norm<<<dim3(4,rows),256>>>(state,norm,w.norm.data(),2048);
        if (gate.values)
            fanout<Encoding::BF16>(w.norm.data(),nullptr,rows,
                {{gate,gains ? gains : w.gains.data()},{down,w.first.data()}});
        else tile_project<Encoding::BF16>(down,w.norm.data(),w.first.data(),nullptr,rows);
        shrink_gate<<<rows,256>>>(w.first.data(),w.temp.data(),4);
        tile_project<Encoding::BF16>(up,w.temp.data(),w.second.data(),nullptr,rows);
        merge_groups<<<dim3(8,rows),256>>>(w.norm.data(),w.second.data(),mixed ? mixed : w.mixed.data(),2048,4);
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
        auto rates=w.third.data();
        auto biases=rates+32*rows;
        fanout<Encoding::MXFP8>(w.mixed.data(),w.scratch.data(),rows,
            {{a,rates},{b,biases},{qkv,w.first.data()},{z,w.second.data()}});
        cast_bf<<<32*rows,256>>>(w.first.data(),w.temp.data());
        causal_conv<1><<<32,256>>>(state.taps.data(),conv,w.temp.data(),w.gated.data(),pos,8192,rows);
        for (unsigned r=0;r<rows;++r) {
            delta_step<<<32,128>>>(state.matrix.data(),w.gated.data()+8192*r,rates+32*r,
                                  biases+32*r,rate,bias,norm,w.second.data()+4096*r,w.context.data()+4096*r);
        }
        tile_project<Encoding::MXFP8>(out,w.context.data(),w.result.data(),w.scratch.data(),rows);
    }
};
struct KV {
    const bool fp8;
    Buffer<uint8_t> keys,values;
    KV(size_t capacity,bool packed)
        :fp8(packed),keys(capacity*512*(packed?1:2)),values(capacity*512*(packed?1:2)) {}
};
struct Full {
    template<class T> void append(Work& w,KV& state,int pos,unsigned rows) const {
        auto* keys=reinterpret_cast<T*>(state.keys.data());
        auto* values=reinterpret_cast<T*>(state.values.data());
        rotate_heads<<<dim3(2,rows),256>>>(w.second.data(),k_norm,keys+pos*512,256,pos,1.e7f);
        cast_bf<<<2*rows,256>>>(w.third.data(),values+pos*512);
        attention<<<dim3(16,rows),256>>>(w.temp.data(),w.first.data(),keys,values,pos+1,w.context.data());
    }
    Projection q,k,v,out;
    const B *q_norm,*k_norm;
    Full(Loader l,const std::string& p)
        : q(l.mx(p+"q_proj",8192,2048)), k(l.mx(p+"k_proj",512,2048)),
          v(l.mx(p+"v_proj",512,2048)), out(l.mx(p+"o_proj",2048,4096)),
          q_norm(l.param<B>(p+"q_norm.weight",{256})), k_norm(l.param<B>(p+"k_norm.weight",{256})) {}
    void apply(Work& w,KV& state,int pos,unsigned rows=1) const {
        fanout<Encoding::MXFP8>(w.mixed.data(),w.scratch.data(),rows,
            {{q,w.first.data()},{k,w.second.data()},{v,w.third.data()}});
        rotate_heads<<<dim3(16,rows),256>>>(w.first.data(),q_norm,w.temp.data(),512,pos,1.e7f);
        if (state.fp8) append<__nv_fp8_e4m3>(w,state,pos,rows);
        else append<B>(w,state,pos,rows);
        tile_project<Encoding::MXFP8>(out,w.context.data(),w.result.data(),w.scratch.data(),rows);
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
        if (!rows || rows>tile_rows || row>available || rows>available-row)
            throw std::out_of_range("invalid lookup payload");
        // Scratch is free until the next MX projection. Upload the two
        // contiguous spans once per tile, with no host repacking.
        auto packed=reinterpret_cast<uint8_t*>(w.scratch.data());
        auto scales=packed+1024*rows;
        checked(cudaMemcpy(packed,batch.weights.data()+1024*row,1024*rows,cudaMemcpyHostToDevice));
        checked(cudaMemcpy(scales,batch.scales.data()+128*row,128*rows,cudaMemcpyHostToDevice));
        unpack_lookup<<<8*rows,256>>>(packed,scales,table.global_scale(),w.mixed.data());
        fanout<Encoding::BF16>(w.mixed.data(),nullptr,rows,{{key,w.first.data()},{value,w.second.data()}});
        cast_bf<<<32*rows,256>>>(w.first.data(),w.temp.data());
        dim3 groups(4,rows);
        group_norm<<<groups,256>>>(w.temp.data(),key_norm,w.norm.data(),2048);
        group_norm<<<groups,256>>>(state,query_norm,w.temp.data(),2048);
        lookup_gate<<<groups,256>>>(w.norm.data(),w.temp.data(),w.second.data(),w.gated.data());
        group_norm<<<groups,256>>>(w.gated.data(),conv_norm,w.norm.data(),2048);
        causal_conv<3><<<32,256>>>(history,taps,w.norm.data(),w.temp.data(),pos,8192,rows);
        add_lookup<<<32*rows,256>>>(state,w.gated.data(),w.temp.data());
        checked(cudaGetLastError());
    }
};
} // namespace mixed_moe
