#pragma once
#include "layers.cuh"

namespace sd15 {
class VAE : public Layers {
public:
    VAE(Arena& a,const fs::path& root):Layers(a,root/"vae/diffusion_pytorch_model.fp16.safetensors") {}
    Tensor initial(Tensor latent) {
        auto x=conv("post_quant_conv",latent,4);
        x=conv("decoder.conv_in",x,512,64);
        x=residual("decoder.mid_block.resnets.0",x,512,64);
        string att="decoder.mid_block.attentions.0";
        auto h=norm(att+".group_norm",x,64,1e-6f,false);
        x=add(attention(att,h,h,1,1),x);
        x=residual("decoder.mid_block.resnets.1",x,512,64);
        return x;
    }
    struct State {
        Tensor x{};
        int block=0;
    };
    bool advance(State& state,Tensor latent) {
        auto& x=state.x;
        if(state.block==0) {
            x=initial(latent);
        } else if(state.block<=12) {
            int i=(state.block-1)/3, j=(state.block-1)%3, side=64<<i;
            string name="decoder.up_blocks."+std::to_string(i);
            int out=i<2 ? 512 : i==2 ? 256 : 128;
            x=residual(name+".resnets."+std::to_string(j),x,out,side);
            if(j==2 && i<3) x=upsample(name+".upsamplers.0.conv",x,side);
        } else {
            x=conv("decoder.conv_out",norm("decoder.conv_norm_out",x,512,1e-6f),3,512);
            return true;
        }
        ++state.block;
        return false;
    }
    Tensor decode(Tensor latent) {
        State state;
        while(!advance(state,latent)) {}
        return state.x;
    }
};
}
