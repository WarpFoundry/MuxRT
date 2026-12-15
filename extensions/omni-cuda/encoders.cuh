#pragma once
#include "../cuda-common/spectrogram.cuh"
#include "operators.cuh"
#include "features.hpp"

namespace omni {
struct Encoders {
    // The original 3420 channels miss both tensor-core tile boundaries.
    // Extend the intermediate width at load. Zero rows, bias and columns
    // make the extra channels inert through SwiGLU and the down projection.
    static constexpr int image_inner=3456;
    struct Projection {
        Matrix w,b;
        int in,out;
    };
    std::map<string,Projection> projections;
    std::map<string,Matrix> norms;
    Matrix biases[36][3];
    float *x=nullptr,*h=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*wide=nullptr,*other=nullptr;
    Weight* scratch=nullptr;
    muxrt_audio::Spectrogram<128,400> spectrum;
    float* features=nullptr;

    Encoders(const Weights& cp, ProgramMemory* pool) {
        std::vector<char> staging(8<<20);
        auto load=[&](string key,Json dims,int width=0)->Matrix {
            const auto& tensor=cp.tensor(key,dims);
            if (!pool) return nullptr;
            auto ptr=static_cast<Weight*>(pool->take(tensor.bytes,key));
            std::ifstream file(tensor.file,std::ios::binary);
            file.seekg(tensor.offset);
            for (size_t i=0;i<tensor.bytes;i+=staging.size()) {
                size_t len=std::min(staging.size(),tensor.bytes-i);
                require(bool(file.read(staging.data(),len)),"short tensor "+key);
                check(cudaMemcpy(ptr+i/2,staging.data(),len,cudaMemcpyHostToDevice));
            }
            if (width && packed(width)) pack<<<tensor.bytes/512,256>>>(ptr);
            return ptr;
        };
        auto fc=[&](string p,int in,int out,bool bias=true,Json dims=nullptr) {
            auto w=load(p+".weight",dims.is_null()?Json::array({out,in}):dims,in);
            projections[p]={w,bias?load(p+".bias",{out}):nullptr,in,out};
        };
        auto visual_mlp=[&](const string& name,bool down) {
            int in=down ? 3420 : 1280, out=down ? 1280 : 3420;
            int stride=down ? image_inner : in, rows=down ? out : image_inner;
            auto padded=[&](string key,Json shape,int width,int pitch)->Matrix {
                const auto& tensor=cp.tensor(key,shape);
                if(!pool) return nullptr;
                size_t bytes=size_t(rows)*pitch*sizeof(Weight);
                auto ptr=static_cast<Weight*>(pool->take(bytes,key));
                check(cudaMemset(ptr,0,bytes));
                staging.resize(std::max(staging.size(),size_t(tensor.bytes)));
                std::ifstream file(tensor.file,std::ios::binary);
                file.seekg(tensor.offset);
                require(bool(file.read(staging.data(),tensor.bytes)),"short tensor "+key);
                check(cudaMemcpy2D(ptr,pitch*2,staging.data(),width*2,width*2,out,cudaMemcpyHostToDevice));
                if(packed(pitch)) pack<<<bytes/512,256>>>(ptr);
                return ptr;
            };
            auto matrix=padded(name+".weight",{out,in},in,stride);
            auto bias=padded(name+".bias",{out},1,1);
            projections[name]={matrix,bias,stride,rows};
        };
        auto norm=[&](string p,bool bias=false) {
            norms[p]=load(p+".weight",{1280});
            if (bias) norms[p+".bias"]=load(p+".bias",{1280});
        };
        for (int i=0;i<36;++i) for (int j=0;j<3;++j) {
            string p="model.layers."+std::to_string(i)+".self_attn.";
            biases[i][j]=load(p+"qkv"[j]+"_proj.bias",{j?256:2048});
        }
        fc("visual.patch_embed.proj",1176,1280,false,{1280,3,2,14,14});
        fc("audio_tower.conv1",384,1280,true,{1280,128,3});
        fc("audio_tower.conv2",3840,1280,true,{1280,1280,3});
        for (int i=0;i<32;++i) {
            string a="audio_tower.layers."+std::to_string(i)+".";
            string p="visual.blocks."+std::to_string(i)+".";
            norm(p+"norm1"); norm(p+"norm2");
            norm(a+"self_attn_layer_norm",true); norm(a+"final_layer_norm",true);
            for (char name:string("qkv")) {
                fc(p+"attn."+name,1280,1280);
                fc(a+"self_attn."+name+"_proj",1280,1280,name!='k');
            }
            fc(p+"attn.proj",1280,1280);
            fc(a+"self_attn.out_proj",1280,1280);
            visual_mlp(p+"mlp.gate_proj",false);
            visual_mlp(p+"mlp.up_proj",false);
            visual_mlp(p+"mlp.down_proj",true);
            fc(a+"fc1",1280,5120);
            fc(a+"fc2",5120,1280);
        }
        norm("visual.merger.ln_q"); norm("audio_tower.ln_post",true);
        fc("visual.merger.mlp.0",5120,5120);
        fc("visual.merger.mlp.2",5120,2048);
        fc("audio_tower.proj",1280,2048);
        if (!pool) return;
        auto buf=[&](size_t n) { return static_cast<float*>(pool->take(n*4,"encoder")); };
        spectrum.load([&](size_t n,const char* label){return pool->take(n,label);},mel_filters());
        features=buf(400*128);
        x=buf(200*1280); h=buf(200*1280);
        q=buf(100*1280); k=buf(100*1280); v=buf(100*1280);
        wide=buf(100*5120); other=buf(100*5120);
        scratch=static_cast<Weight*>(pool->take(256*5120*4,"encoder scratch"));
    }

    void project(const string& name, float* input, float* out, int n,
                 bool residual=false, bool gelu=false) {
        const auto& layer=projections.at(name);
        linear(layer.w,input,out,layer.in,layer.out,n,residual,scratch,false);
        int size=n*layer.out;
        if (layer.b) affine<<<(size+255)/256,256>>>(out,layer.b,layer.out,size,gelu);
    }

    void blocks(bool image,int n) {
        auto normalize=[&](string p) {
            if (image) rms<<<n,256>>>(x,norms.at(p),h,1280,1e-6f);
            else layer_norm<<<n,256>>>(x,h,norms.at(p),norms.at(p+".bias"));
        };
        for (int i=0;i<32;++i) {
            string p=(image?"visual.blocks.":"audio_tower.layers.")+std::to_string(i)+".";
            normalize(p+(image?"norm1":"self_attn_layer_norm"));
            auto a=p+(image?"attn.":"self_attn.");
            project(a+(image?"q":"q_proj"),h,q,n);
            project(a+(image?"k":"k_proj"),h,k,n);
            project(a+(image?"v":"v_proj"),h,v,n);
            if (image) vision_axes<<<dim3(n,16,2),40>>>(q,k);
            full_attention<<<dim3(n,image?16:20),128>>>(q,k,v,h,n,image?80:64);
            project(a+(image?"proj":"out_proj"),h,x,n,true);
            normalize(p+(image?"norm2":"final_layer_norm"));
            if (image) {
                project(p+"mlp.gate_proj",h,wide,n);
                project(p+"mlp.up_proj",h,other,n);
                swiglu<<<(image_inner*n+255)/256,256>>>(wide,other,n*image_inner);
                project(p+"mlp.down_proj",wide,x,n,true);
            } else {
                project(p+"fc1",h,wide,n,false,true);
                project(p+"fc2",wide,x,n,true);
            }
        }
    }

    void vision(const std::vector<uint8_t>& rgb,float* output) {
        auto values=patches(rgb);
        check(cudaMemcpy(wide,values.data(),values.size()*4,cudaMemcpyHostToDevice));
        project("visual.patch_embed.proj",wide,x,64);
        blocks(true,64);
        rms<<<64,256>>>(x,norms.at("visual.merger.ln_q"),h,1280,1e-6f);
        project("visual.merger.mlp.0",h,wide,16,false,true);
        project("visual.merger.mlp.2",wide,output,16);
        check(cudaDeviceSynchronize());
    }

    void audio(const std::vector<uint8_t>& pcm,float* output) {
        int frames=pcm.size()/320;
        spectrum.run(pcm,features,frames,true);
        for (int start=0;start<frames;start+=200) {
            int len=std::min(200,frames-start), n=len/2;
            unroll_audio<<<len,256>>>(features+128*start,wide,128,len,1);
            project("audio_tower.conv1",wide,x,len,false,true);
            unroll_audio<<<n,256>>>(x,wide,1280,len,2);
            project("audio_tower.conv2",wide,x,n,false,true);
            audio_position<<<n,256>>>(x);
            blocks(false,n);
            pool_audio<<<n/2,256>>>(x,h);
            layer_norm<<<n/2,256>>>(h,x,norms.at("audio_tower.ln_post"),norms.at("audio_tower.ln_post.bias"));
            project("audio_tower.proj",x,output+(start/4)*2048,n/2);
        }
        check(cudaDeviceSynchronize());
    }
};
} // namespace omni
