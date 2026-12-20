#pragma once
#include "layers.cuh"

namespace sd15 {
class VAE : public Layers {
    using Graph=muxrt::execution::BlockGraph<Tensor,Tensor>;
    using Inputs=Graph::Inputs;
    Graph graph;
public:
    using State=Graph::Cursor;
    VAE(Arena& a,const fs::path& root):Layers(a,root/"vae/diffusion_pytorch_model.fp16.safetensors") {
        auto config=metadata(root/"vae/config.json");
        require(config.at("layers_per_block")==2 &&
                config.at("block_out_channels")==Json({128,256,512,512}) &&
                config.at("up_block_types")==Json({"UpDecoderBlock2D","UpDecoderBlock2D",
                                                   "UpDecoderBlock2D","UpDecoderBlock2D"}),
                "unsupported VAE topology");
        auto channels=config.at("block_out_channels").get<std::vector<int>>();
        auto x=graph.add({},[this](const Tensor& latent,Inputs) {
            auto y=conv("post_quant_conv",latent,4);
            y=conv("decoder.conv_in",y,512,64);
            y=residual("decoder.mid_block.resnets.0",y,512,64);
            string att="decoder.mid_block.attentions.0";
            auto h=norm(att+".group_norm",y,64,1e-6f,false);
            y=add(attention(att,h,h,1,1),y);
            return residual("decoder.mid_block.resnets.1",y,512,64);
        },true);
        int layers=config.at("layers_per_block"),side=64;
        for(size_t i=0;i<channels.size();++i) {
            string name="decoder.up_blocks."+std::to_string(i);
            int out=channels[channels.size()-1-i];
            for(int j=0;j<=layers;++j) {
                string key=name+".resnets."+std::to_string(j);
                bool sample=j==layers && i+1<channels.size();
                x=graph.add({x},[=](const Tensor&,Inputs in) {
                    return residual(key,in[0],out,side);
                },!sample);
                if(sample) {
                    x=graph.add({x},[=](const Tensor&,Inputs in) {
                        return upsample(name+".upsamplers.0.conv",in[0],side);
                    },true);
                    side*=2;
                }
            }
        }
        graph.add({x},[=](const Tensor&,Inputs in) {
            return conv("decoder.conv_out",norm("decoder.conv_norm_out",in[0],side,1e-6f),3,side);
        });
        graph.compile();
    }
    bool advance(State& state,Tensor latent) { return graph.advance(state,latent); }
    Tensor decode(Tensor latent) { return graph.run(latent); }
};
}
