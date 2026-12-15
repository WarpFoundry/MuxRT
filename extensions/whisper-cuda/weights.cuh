#pragma once
#include "features.cuh"
#include <map>
#include <string>

namespace whisper {
using std::string;
inline void require(bool ok,const string& reason) {
    if(!ok) throw std::runtime_error(reason);
}

inline Json metadata(const fs::path& path) {
    require(fs::file_size(path)<4*1024*1024,"oversized metadata");
    return Json::parse(std::ifstream(path));
}

__global__ void convert(const float* src,half* dst,int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<count) dst[i]=__float2half(src[i]);
}

struct Linear {
    const half *w,*b;
};
struct Attention {
    Linear norm,q,k,v,out;
};
struct Block {
    Attention self,cross;
    Linear norm,fc1,fc2;
};

// Validate the complete layout before admitting a model. The original
// checkpoint stays FP32 on disk. Conversion runs once at upload.
class Weights {
    fs::path path;
    Json header;
    size_t offset=0,count=0;
    half* device=nullptr;
    const half* tensor(const string& name,std::initializer_list<int> shape) const {
        const auto& t=header.at("model."+name);
        const auto& r=t.at("data_offsets");
        require(t.at("dtype")=="F32" && t.at("shape")==Json(shape) &&
                r.is_array() && r.size()==2 && r[0].is_number_unsigned() &&
                r[1].is_number_unsigned(),"invalid tensor "+name);
        size_t begin=r[0],end=r[1],bytes=4;
        for(int d:shape) bytes*=d;
        require(begin%32==0 && begin<end && end<=4*count && end-begin==bytes,"invalid tensor range "+name);
        return device ? device+begin/4 : nullptr;
    }
    Linear norm(const string& name) const {
        return {tensor(name+".weight",{384}),tensor(name+".bias",{384})};
    }
    Linear linear(const string& name,int in=384,int out=384,bool bias=true) const {
        return {tensor(name+".weight",{out,in}),bias ? tensor(name+".bias",{out}) : nullptr};
    }
    Attention attention(const string& name) const {
        return {norm(name+"_layer_norm"),linear(name+".q_proj"),linear(name+".k_proj",384,384,false),
                linear(name+".v_proj"),linear(name+".out_proj")};
    }
    void bind() {
        conv1={tensor("encoder.conv1.weight",{384,80,3}),tensor("encoder.conv1.bias",{384})};
        conv2={tensor("encoder.conv2.weight",{384,384,3}),tensor("encoder.conv2.bias",{384})};
        enc_pos=tensor("encoder.embed_positions.weight",{1500,384});
        dec_pos=tensor("decoder.embed_positions.weight",{448,384});
        tokens=tensor("decoder.embed_tokens.weight",{51865,384});
        enc_norm=norm("encoder.layer_norm");
        dec_norm=norm("decoder.layer_norm");
        for(int i=0;i<8;i++) {
            auto& layer=i<4 ? encoder[i] : decoder[i-4];
            string prefix=(i<4 ? "encoder.layers." : "decoder.layers.")+std::to_string(i%4)+".";
            layer.self=attention(prefix+"self_attn");
            if(i>=4) layer.cross=attention(prefix+"encoder_attn");
            layer.norm=norm(prefix+"final_layer_norm");
            layer.fc1=linear(prefix+"fc1",384,1536);
            layer.fc2=linear(prefix+"fc2",1536,384);
        }
    }
public:
    Linear conv1,conv2,enc_norm,dec_norm;
    const half *enc_pos,*dec_pos,*tokens;
    Block encoder[4]{},decoder[4]{};
    std::vector<int> suppress,begin;
    explicit Weights(const fs::path& root):path(root/"model.safetensors") {
        auto c=metadata(root/"config.json");
        require(c.at("model_type")=="whisper" && c.at("d_model")==384 &&
                c.at("encoder_layers")==4 && c.at("decoder_layers")==4 &&
                c.at("encoder_attention_heads")==6 && c.at("decoder_attention_heads")==6 &&
                c.at("activation_function")=="gelu" && c.at("vocab_size")==51865 &&
                c.at("decoder_start_token_id")==50258 && c.at("eos_token_id")==50257,
                "expected multilingual Whisper-tiny");
        auto gen=metadata(root/"generation_config.json");
        require(gen.at("lang_to_id").at("<|en|>")==50259 && gen.at("task_to_id").at("transcribe")==50359 &&
                gen.at("no_timestamps_token_id")==50363,"unsupported transcription tokens");
        suppress=gen.at("suppress_tokens").get<std::vector<int>>();
        begin=gen.at("begin_suppress_tokens").get<std::vector<int>>();
        for(const auto* list:{&suppress,&begin})
            for(int id:*list) require(id>=0 && id<51865,"invalid suppression id");
        uint64_t n=0;
        std::ifstream file(path,std::ios::binary);
        file.read(reinterpret_cast<char*>(&n),8);
        require(file && n>0 && n<=2097152,"invalid safetensors header");
        auto length=fs::file_size(path);
        offset=n+8;
        require(length>offset && length<=180*1024*1024 && (length-offset)%4==0,"invalid Whisper size");
        count=(length-offset)/4;
        string raw(n,0);
        require(bool(file.read(raw.data(),n)),"truncated header");
        header=Json::parse(raw);
        bind();
    }
    template<class Allocate> void allocate(Allocate alloc) {
        device=static_cast<half*>(alloc(count*2,"weights"));
    }
    void upload(float* staging,int chunk) {
        std::vector<float> host(chunk);
        std::ifstream file(path,std::ios::binary);
        file.seekg(offset);
        for(size_t i=0;i<count;i+=chunk) {
            int size=std::min<size_t>(chunk,count-i);
            require(bool(file.read(reinterpret_cast<char*>(host.data()),size*4)),"truncated checkpoint");
            check(cudaMemcpy(staging,host.data(),size*4,cudaMemcpyHostToDevice));
            convert<<<(size+255)/256,256>>>(staging,device+i,size);
        }
        bind();
    }
};
}
