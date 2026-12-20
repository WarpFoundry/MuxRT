#pragma once
#include "unet.cuh"
#include "vae.cuh"

namespace sd15 {
class Pipeline {
    static constexpr size_t ceiling=1536ULL<<20;
    Arena arena{ceiling};
    size_t workspace_bytes() const {
        if (arena) return arena.bytes();
        constexpr size_t granule=32ULL<<20;
        return std::min(ceiling,((arena.bytes()+granule-1)/granule+1)*granule);
    }
    Tokenizer tokenize;
    Schedule schedule;
    clip::Encoder encoder;
    UNet net;
    VAE vae;
public:
    explicit Pipeline(const fs::path& root,const Json& profile)
        :tokenize(root),schedule(root),encoder(root),net(arena,root),vae(arena,root,profile.at("vae")) {
        // Walk all shapes without CUDA before a device grant is requested.
        Tensor context{arena.take(clip::elements),154,768};
        Tensor latent{arena.take(16384),4096,4};
        net.step(latent,context,schedule,0,20,7.5f);
        // The whole decoder holds the scaled input longer than the sliced path.
        vae.decode(scale(latent));
        VAE::State state;
        while(!vae.advance(state,state.initial() ? scale(latent) : Tensor{})) {}
    }
    size_t bytes() const {
        return encoder.bytes()+net.parameter_bytes()+vae.parameter_bytes()+workspace_bytes();
    }
    template<class Allocate> void load(Allocate alloc) {
        encoder.load(alloc);
        net.load(alloc);
        vae.load(alloc);
        auto capacity=workspace_bytes();
        arena.bind(alloc(capacity,"workspace"),capacity);
    }
    Tensor condition(const string& text,const string& negative) {
        auto ids=tokenize(negative),positive=tokenize(text);
        ids.insert(ids.end(),positive.begin(),positive.end());
        Tensor context{arena.take(clip::elements),154,768};
        encoder.encode(ids,context.ptr());
        return context;
    }
    Tensor noise(const std::vector<half>& chw) {
        require(chw.size()==16384,"expected 4x64x64 noise");
        Tensor latent{arena.take(16384),4096,4};
        std::vector<half> hwc(16384);
        for(int i=0;i<16384;i++) hwc[i]=chw[i%4*4096+i/4];
        check(cudaMemcpy(latent.ptr(),hwc.data(),32768,cudaMemcpyHostToDevice));
        return latent;
    }
    void denoise(Tensor latent,Tensor context,int index,int steps,float guidance) {
        net.step(latent,context,schedule,index,steps,guidance);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(0));
    }
    bool denoise_block(UNet::State& state,Tensor latent,Tensor context,int index,int steps,float guidance) {
        bool done=net.advance(state,latent,context,schedule,index,steps,guidance);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(0));
        return done;
    }
    Tensor scale(Tensor latent) {
        Tensor scaled{arena.take(16384),4096,4};
        if(arena) ops::scale_latent<<<64,256>>>(latent.ptr(),scaled.ptr());
        return scaled;
    }
    bool decode_block(VAE::State& state,Tensor latent) {
        bool done=vae.advance(state,state.initial() ? scale(latent) : Tensor{});
        check(cudaGetLastError());
        check(cudaStreamSynchronize(0));
        return done;
    }
    std::vector<uint8_t> decode(Tensor latent) {
        return pixels(vae.decode(scale(latent)));
    }
    std::vector<uint8_t> pixels(Tensor image) {
        std::vector<half> cpu(image.size());
        check(cudaMemcpy(cpu.data(),image.ptr(),image.size()*2,cudaMemcpyDeviceToHost));
        std::vector<uint8_t> rgb(image.size());
        for(int i=0;i<image.size();i++) {
            float v=cpu[i];
            if(!std::isfinite(v)) throw std::runtime_error("non-finite decoder output");
            float pixel=__half2float(__float2half(v*0.5f+0.5f));
            rgb[i]=uint8_t(std::nearbyint(std::clamp(pixel,0.f,1.f)*255));
        }
        return rgb;
    }
};
}
