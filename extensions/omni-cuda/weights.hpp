#pragma once
#include "../dense-cuda/decoder.cuh"

namespace omni {
using namespace dense;
using std::string;

// Keep only the Thinker subtree. Talker and vocoder data share these shards
// and stay on disk. The supported profile is the 3B BF16 release.
class Weights {
    std::map<string,Tensor> views;
    std::set<string> files{"config.json","model.safetensors.index.json"};
    size_t bytes=0;

    static Shape text(Json cfg) {
        require(cfg.at("architectures")==Json::array({"Qwen2_5OmniModel"}) &&
                cfg.at("model_type")=="qwen2_5_omni","expected Omni checkpoint");
        const auto& thinker=cfg.at("thinker_config");
        auto t=thinker.at("text_config");
        require(t.at("rope_scaling").at("mrope_section")==Json::array({16,24,24}) &&
                t.at("rope_theta")==1000000 && thinker.at("image_token_index")==151655 &&
                thinker.at("audio_token_index")==151646 &&
                thinker.at("vision_config").at("depth")==32 &&
                thinker.at("audio_config").at("encoder_layers")==32,"unsupported Thinker configuration");
        t.erase("rope_scaling");
        t["architectures"]=cfg.at("architectures");
        Shape s(t,{{"architecture","Qwen2_5OmniModel"},{"model_type","qwen2_5_omni_text"},{"qk_norm",false}});
        require(s.hidden==2048 && s.layers==36 && s.heads==16 && s.kv==2 &&
                s.inner==11008 && s.vocab==151936 && !s.tied,"expected 3B Thinker");
        return s;
    }

public:
    Shape shape;
    explicit Weights(const fs::path& root) : shape(text(read_json(root/"config.json"))) {
        const Json index=read_json(root/"model.safetensors.index.json").at("weight_map");
        std::set<string> shards;
        for (const auto& [key,val]:index.items()) {
            if (key.rfind("thinker.",0)) continue;
            const auto name=val.get<string>();
            require(fs::path(name).filename()==name && fs::path(name).extension()==".safetensors" &&
                    name.find('\0')==string::npos,"invalid shard filename");
            shards.insert(name);
        }
        for (const auto& name:shards) {
            files.insert(name);
            auto path=root/name;
            std::ifstream stream(path,std::ios::binary);
            uint64_t n=0;
            stream.read(reinterpret_cast<char*>(&n),8);
            require(stream && n && n<=32*1024*1024,"bad header");
            string raw(n,' ');
            require(bool(stream.read(raw.data(),n)),"truncated header");
            Json header=Json::parse(raw);
            size_t length=fs::file_size(path)-8-n;
            for (const auto& [key,val]:header.items()) {
                if (key.rfind("thinker.",0)) continue;
                const auto& off=val.at("data_offsets");
                require(index.at(key)==name && val.at("dtype")=="BF16" && off.is_array() &&
                        off.size()==2 && off[0].is_number_unsigned() && off[1].is_number_unsigned(),
                        "invalid Thinker tensor "+key);
                size_t start=off[0],end=off[1],size=2;
                const auto& dims=val.at("shape");
                require(dims.is_array() && !dims.empty() && dims.size()<=5,"invalid rank");
                for (const auto& d:dims) {
                    auto width=dimension(d,524288);
                    require(size<=length/width,"oversized tensor");
                    size*=width;
                }
                require(start<end && end<=length && end-start==size &&
                        views.emplace(key.substr(8),Tensor{path,8+n+start,size,dims}).second,
                        "invalid range "+key);
                bytes+=size;
                require(bytes<12ull*1024*1024*1024,"oversized Thinker");
            }
        }
        get("model.embed_tokens",{151936,2048});
        get("model.norm",{2048}); get("lm_head",{151936,2048});
        for (unsigned i=0;i<36;++i) {
            string p="model.layers."+std::to_string(i)+".";
            get(p+"input_layernorm",{2048});get(p+"post_attention_layernorm",{2048});
            for (string name:{"q","k","v"}) {
                auto prefix=p+"self_attn."+name+"_proj";
                int width=name=="q"?2048:256;
                get(prefix,{width,2048});
                tensor(prefix+".bias",{width});
            }
            get(p+"self_attn.o_proj",{2048,2048});
            get(p+"mlp.gate_proj",{11008,2048});get(p+"mlp.up_proj",{11008,2048});
            get(p+"mlp.down_proj",{2048,11008});
        }
        get("visual.patch_embed.proj",{1280,3,2,14,14});
        get("audio_tower.conv1",{1280,128,3});
    }

    const Tensor& tensor(const string& key, Json shape) const {
        auto it=views.find(key);
        require(it!=views.end() && (shape.is_null() || it->second.shape==shape),"bad tensor "+key);
        return it->second;
    }
    const Tensor& get(const string& name, Json shape=nullptr) const {
        return tensor(name+".weight",shape);
    }
    Json describe() const {
        const auto mib=((bytes+1048575)>>20)+1024;
        return {{"files",files},{"target",{{"context",1024},{"max_sessions",1},{"chunk",256},
            {"resident_mib",{{"$device",mib},{"cpu:0",512}}},{"work_mib",{{"$device",16}}},
            {"session_mib",Json::object()}}}};
    }
};
} // namespace omni
