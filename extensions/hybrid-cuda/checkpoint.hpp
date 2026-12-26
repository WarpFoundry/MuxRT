#pragma once
#include <muxrt/generation.hpp>
#include <muxrt/safetensors.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <cmath>
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
#include "trials/shape.hpp"
#endif

namespace hybrid {
using namespace muxrt;
namespace fs=std::filesystem;
inline void require(bool ok,const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
inline Json read(const fs::path& path) {
    require(fs::file_size(path)<=16u<<20,"oversized metadata");
    return Json::parse(std::ifstream(path));
}
inline int extent(const Json& n,int max=65536) {
    require(n.is_number_unsigned() && n>0 && n<=max,"invalid model dimension");
    return n.get<int>();
}

struct Shape {
    int hidden,inner,vocab,heads,kv,dim,rope,key_heads,channels,key,value,taps,context,sessions,chunk;
    float eps,theta;
    std::vector<bool> recurrent;
    int q() const {return heads*dim;}
    int k() const {return kv*dim;}
    int v() const {return channels*value;}
    int packed() const {return 2*key_heads*key+v();}
    int scan_width() const {return channels*(2*key+value);}
    int filter_scratch() const {return key_heads==channels ? 0 : packed();}
    size_t partial_rows() const {
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
        if(chunk::alignment(chunk,taps,key,value,hidden,channels)==16) return 16;
#endif
        return 0;
    }
    size_t partial_bytes() const {return partial_rows()*(2*scan_width()+16*channels);}
    size_t history() const {return size_t(packed())*(taps-1);}
    size_t state() const {return size_t(v())*key;}
    size_t scratch() const {
        return size_t(chunk)*(3*hidden+std::max(2*inner,std::max(3*q()+2*k(),2*scan_width()+filter_scratch()+2*v()+2*channels)));
    }
    Shape(const Json& c,const Json& plugin) {
        hidden=extent(c.at("hidden_size")); inner=extent(c.at("intermediate_size"));
        vocab=extent(c.at("vocab_size"),1048576);
        heads=extent(c.at("num_attention_heads"),256); kv=extent(c.at("num_key_value_heads"),heads);
        dim=extent(c.at("head_dim"),256);
        channels=extent(c.at("linear_num_value_heads"),256);
        key_heads=extent(c.at("linear_num_key_heads"),channels);
        require(channels%key_heads==0,"linear value heads must be a multiple of key heads");
        key=extent(c.at("linear_key_head_dim"),256);
        value=extent(c.at("linear_value_head_dim"),256);
        taps=extent(c.at("linear_conv_kernel_dim"),32);
        const auto& rotary=c.at("rope_parameters");
        theta=rotary.at("rope_theta"); eps=c.at("rms_norm_eps");
        double span=dim*rotary.at("partial_rotary_factor").get<double>();
        require(span>=2 && span<=dim && span==int(span) && int(span)%2==0 &&
                rotary.at("rope_type")=="default" && theta>0 && std::isfinite(theta) &&
                eps>0 && std::isfinite(eps),"unsupported rotary or RMS config");
        rope=int(span);
        require(!c.contains("quantization_config") &&
                c.at("hidden_act")=="silu" && c.at("tie_word_embeddings")==true &&
                c.at("attn_output_gate")==true && c.at("attention_bias")==false &&
                heads%kv==0 && taps>1 &&
                hidden%16==0 && inner%16==0 && dim%16==0 && key%32==0 && value%16==0,
                "unsupported projection or gate layout");
        const auto& layers=c.at("layer_types");
        require(layers.is_array() && layers.size()==extent(c.at("num_hidden_layers"),256),"invalid layers");
        for (const auto& t:layers) {
            require(t=="linear_attention" || t=="full_attention","unsupported mixer");
            recurrent.push_back(t=="linear_attention");
        }
        require(std::count(recurrent.begin(),recurrent.end(),true)>0 &&
                std::count(recurrent.begin(),recurrent.end(),false)>0,"expected hybrid layers");
        int limit=std::min(8192,extent(c.at("max_position_embeddings"),1<<28));
        context=plugin.contains("context_tokens") ? extent(plugin.at("context_tokens"),limit) : std::min(2048,limit);
        sessions=plugin.contains("max_sessions") ? extent(plugin.at("max_sessions"),16) : 2;
        chunk=std::min(512,context);
    }
    Json layout() const {
        int count=std::count(recurrent.begin(),recurrent.end(),true);
        auto layout=llm::GenerationPlan::layout(recurrent.size()-count,context,4*k(),"bf16","token-major-kv");
        auto add=[&](size_t bytes,const char* dtype,const char* format) {
            layout["groups"].push_back({{"kind","recurrent"},{"layers",count},{"bytes_per_token",0},
                {"bytes_per_seq",bytes},{"dtype",dtype},{"format",format}});
        };
        add(state()*4,"f32","delta-value-key");
        add(history()*2,"bf16","depthwise-history");
        if(partial_rows()) {
            add(partial_rows()*2*scan_width(),"bf16","partial-window");
            add(partial_rows()*16*channels,"f32","partial-controls");
        }
        return layout;
    }
};

// The adapter owns all checkpoint names. The runner consumes ordered blocks.
struct Tensor {fs::path file; size_t offset,bytes;};
struct LayerLayout {
    Tensor input,post,gate,up,down;
    Tensor q,k,v,o,qn,kn;
    Tensor qkv,z,a,b,conv,bias,log_rate,scale;
};
// Convert the versioned graph ABI into the same validated tensor roles as
// directory imports. The graph owns block order and names, never file paths.
struct Bindings {
    Json config;
    std::vector<std::string> tails;
    bool graph_rounding=false;
    std::map<std::string,std::string> names;
    Bindings(const Json& doc,const Json& plugin) {
        if(plugin.at("model_type")!="muxrt_blocks_v1") {
            config=doc.at("text_config");
            require(config.at("model_type")=="qwen3_5_text","unexpected checkpoint type");
            return;
        }
        require(doc.at("model_type")=="muxrt_blocks_v1" && !doc.contains("quantization_config"),
                "unexpected block format");
        config=doc.at("dimensions");
        require(config.is_object() && !config.contains("layer_types"),"unexpected layer override");
        std::set<std::string> used;
        auto bind=[&](const Json& owner,const char* role,const std::string& key) {
            auto id=owner.at(role).get<std::string>();
            require(!id.empty() && used.insert(id).second,"invalid or duplicate binding");
            names.emplace(key,id);
        };
        bind(doc,"embedding","embed_tokens.weight");
        bind(doc,"norm","norm.weight");
        const auto& blocks=doc.at("blocks");
        require(blocks.is_array() && !blocks.empty() && blocks.size()<=256,"invalid block count");
        config["num_hidden_layers"]=blocks.size();
        config["layer_types"]=Json::array();
        int index=0;
        for(const auto& b:blocks) {
            // Rounding affects cached state, so bind one choice across the graph.
            const bool declared=b.contains("rounding");
            if(declared) require(b.at("rounding")=="graph","invalid rounding policy");
            if(!index) graph_rounding=declared;
            require(graph_rounding==declared,"incomplete rounding policy");
            if(b.contains("prefill_tail")) {
                const auto& mode=b.at("prefill_tail");
                require(mode=="matrix" || mode=="scalar" || mode=="ffn-matrix" || mode=="mixer-matrix","invalid prefill_tail");
                tails.push_back(mode.get<std::string>());
            }
            auto p="layers."+std::to_string(index++)+".";
            bind(b,"input",p+"input_layernorm.weight");
            bind(b,"post",p+"post_attention_layernorm.weight");
            for(auto role:{"gate","up","down"}) bind(b,role,p+"mlp."+role+"_proj.weight");
            if(b.at("kind")=="delta") {
                require(b.size()==15 + b.contains("prefill_tail") + declared,"unexpected delta fields");
                config["layer_types"].push_back("linear_attention");
                p+="linear_attn.";
                for(auto role:{"qkv","z","a","b"}) bind(b,role,p+"in_proj_"+role+".weight");
                bind(b,"out",p+"out_proj.weight");
                bind(b,"filter",p+"conv1d.weight");
                bind(b,"bias",p+"dt_bias");
                bind(b,"rate",p+"A_log");
                bind(b,"scale",p+"norm.weight");
            } else {
                require(b.at("kind")=="gqa" && b.size()==12 + b.contains("prefill_tail") + declared,"invalid attention block");
                config["layer_types"].push_back("full_attention");
                p+="self_attn.";
                for(auto role:{"q","k","v","o"}) bind(b,role,p+role+"_proj.weight");
                bind(b,"qn",p+"q_norm.weight");
                bind(b,"kn",p+"k_norm.weight");
            }
        }
        require(tails.empty() || tails.size()==blocks.size(),"incomplete prefill_tail policy");
    }
    std::string resolve(const std::string& role) const {
        return names.empty() ? "model.language_model."+role : names.at(role);
    }
};
struct Checkpoint {
    Shape shape;
    std::vector<std::string> tails;
    bool graph_rounding=false;
    Tensor embedding,norm;
    std::vector<LayerLayout> layers;
    std::set<std::string> files{"config.json"};
    size_t bytes=0,session_bytes=0;
    Checkpoint(const fs::path& root,const Json& plugin)
        :Checkpoint(root,plugin,Bindings(read(root/"config.json"),plugin)) {}
    Checkpoint(const fs::path& root,const Json& plugin,const Bindings& bindings)
        :shape(bindings.config,plugin),tails(bindings.tails),graph_rounding(bindings.graph_rounding) {
        auto& s=shape;
        std::map<std::string,SafeTensorFile> shards;
        Json mapping;
        if (fs::exists(root/"model.safetensors.index.json")) {
            files.insert("model.safetensors.index.json");
            mapping=read(root/"model.safetensors.index.json").at("weight_map");
            require(mapping.is_object(),"invalid weight map");
        }
        auto take=[&](std::string name,Json dims,const char* type="BF16") {
            name=bindings.resolve(name);
            std::string file=mapping.is_null() ? "model.safetensors" : mapping.at(name).get<std::string>();
            require(fs::path(file).filename()==file && fs::path(file).extension()==".safetensors" &&
                    file.find('\0')==std::string::npos,"invalid weight filename");
            files.insert(file);
            auto& shard=shards.try_emplace(file,root/file,64u<<20).first->second;
            const auto& t=shard.expect(name,type,dims,2);
            bytes+=t.bytes+256;
            return Tensor{root/file,shard.offset+t.begin,t.bytes};
        };
        embedding=take("embed_tokens.weight",{s.vocab,s.hidden});
        norm=take("norm.weight",{s.hidden});
        for (int i=0;i<s.recurrent.size();++i) {
            layers.emplace_back();
            auto& l=layers.back();
            auto p="layers."+std::to_string(i)+".";
            l.input=take(p+"input_layernorm.weight",{s.hidden});
            l.post=take(p+"post_attention_layernorm.weight",{s.hidden});
            l.gate=take(p+"mlp.gate_proj.weight",{s.inner,s.hidden});
            l.up=take(p+"mlp.up_proj.weight",{s.inner,s.hidden});
            l.down=take(p+"mlp.down_proj.weight",{s.hidden,s.inner});
            if (s.recurrent[i]) {
                p+="linear_attn.";
                l.qkv=take(p+"in_proj_qkv.weight",{s.packed(),s.hidden});
                l.z=take(p+"in_proj_z.weight",{s.v(),s.hidden});
                l.a=take(p+"in_proj_a.weight",{s.channels,s.hidden});
                l.b=take(p+"in_proj_b.weight",{s.channels,s.hidden});
                l.o=take(p+"out_proj.weight",{s.hidden,s.v()});
                l.conv=take(p+"conv1d.weight",{s.packed(),1,s.taps});
                l.bias=take(p+"dt_bias",{s.channels});
                l.log_rate=take(p+"A_log",{s.channels},"F32");
                l.scale=take(p+"norm.weight",{s.value},"F32");
                session_bytes+=4*s.state()+2*s.history()+s.partial_bytes();
                bytes+=512+(s.partial_rows() ? 256 : 0);
            } else {
                p+="self_attn.";
                l.q=take(p+"q_proj.weight",{2*s.q(),s.hidden});
                l.k=take(p+"k_proj.weight",{s.k(),s.hidden});
                l.v=take(p+"v_proj.weight",{s.k(),s.hidden});
                l.o=take(p+"o_proj.weight",{s.hidden,s.q()});
                l.qn=take(p+"q_norm.weight",{s.dim});
                l.kn=take(p+"k_norm.weight",{s.dim});
                session_bytes+=size_t(s.context)*s.k()*4;
                bytes+=512;
            }
        }
        bytes+=2*s.scratch()+16*s.chunk*s.channels+2*s.vocab+4096;
    }
    Json describe() const {
        auto& s=shape;
        Json result={{"files",files},{"target",{
            {"context",s.context},{"chunk",s.chunk},{"max_sessions",s.sessions},
            {"opening_timing_input",{{"generate","/input_ids"}}},
            {"step_batch",{{"generate",s.sessions}}},{"state_spec",s.layout()},
            {"resident_mib",{{"$device",CudaFixedPool::resident_mib(bytes)},{"cpu:0",128}}},
            {"work_mib",{{"$device",16}}},{"session_mib",{{"$device",(session_bytes+1048575)/1048576}}}
        }}};
        if(graph_rounding) result["target"]["worker_options"]["rounding"]="graph";
        if(!tails.empty()) result["target"]["worker_options"]["prefill_tails"]=tails;
        return result;
    }
};
}
