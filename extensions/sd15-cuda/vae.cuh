#pragma once
#include "layers.cuh"

namespace sd15 {
class VAE : public Layers {
public:
    VAE(Arena& a,const fs::path& root):Layers(a,root/"vae/diffusion_pytorch_model.fp16.safetensors") {}
    Tensor decode(Tensor latent) {
        auto x=conv("post_quant_conv",latent,4);
        x=conv("decoder.conv_in",x,512,64);
        x=residual("decoder.mid_block.resnets.0",x,512,64);
        string att="decoder.mid_block.attentions.0";
        auto h=norm(att+".group_norm",x,64,1e-6f,false);
        x=add(attention(att,h,h,1,1),x);
        x=residual("decoder.mid_block.resnets.1",x,512,64);
        int side=64;
        for(int i=0;i<4;++i) {
            string name="decoder.up_blocks."+std::to_string(i);
            int out=i<2 ? 512 : i==2 ? 256 : 128;
            for(int j=0;j<3;++j)
                x=residual(name+".resnets."+std::to_string(j),x,out,side);
            if(i<3) {
                x=upsample(name+".upsamplers.0.conv",x,side);
                side*=2;
            }
        }
        return conv("decoder.conv_out",norm("decoder.conv_norm_out",x,512,1e-6f),3,512);
    }
};
}
