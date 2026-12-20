#pragma once
#include <set>
#include "layers.cuh"

namespace sd15 {
class VAE : public Layers {
    using Graph=muxrt::execution::BlockGraph<Tensor,Tensor>;
    using Inputs=Graph::Inputs;
    Graph graph;
public:
    using State=Graph::Cursor;
    VAE(Arena& a,const fs::path& root,const Json& plan):Layers(a,root/"vae/diffusion_pytorch_model.fp16.safetensors") {
        auto config=metadata(root/"vae/config.json");
        require(config.at("layers_per_block")==2 &&
                config.at("block_out_channels")==Json({128,256,512,512}) &&
                config.at("up_block_types")==Json({"UpDecoderBlock2D","UpDecoderBlock2D",
                                                   "UpDecoderBlock2D","UpDecoderBlock2D"}),
                "unsupported VAE topology");
        const auto& blocks=plan.at("blocks");
        require(plan.at("version").is_number_unsigned() && plan.at("version")==1 &&
                blocks.is_array() && blocks.size()==21,"unsupported VAE graph");
        auto x=graph.add({},[](const Tensor& latent,Inputs) { return latent; });
        std::set<string> names;
        int side=64,channels=4;
        bool attended=false;
        for(size_t i=0;i<blocks.size();++i) {
            const auto& block=blocks[i];
            string op=block.at("op");
            if(i+1==blocks.size()) {
                require(op=="rgb" && side==512 && channels==128 && attended,"invalid VAE output");
                graph.add({x},[=](const Tensor&,Inputs in) {
                    auto h=norm("decoder.conv_norm_out",in[0],side,1e-6f);
                    return conv("decoder.conv_out",h,3,side);
                });
                break;
            }
            string name=block.at("name");
            require(names.insert(name).second,"duplicate VAE block");
            if(i<2) {
                require(op=="conv" && name==(i ? "decoder.conv_in" : "post_quant_conv"),
                        "invalid VAE input");
                channels=i ? 512 : 4;
                x=graph.add({x},[=](const Tensor&,Inputs in) {
                    return conv(name,in[0],channels,i ? side : 0);
                });
            } else if(op=="residual") {
                const auto& width=block.at("channels");
                require(width.is_number_unsigned() && (width==512 || width==256 || width==128),
                        "invalid VAE width");
                channels=width.get<int>();
                // Yield after a complete stage, keeping its optional resize together.
                bool boundary=attended && blocks[i+1].at("op")!="upsample";
                x=graph.add({x},[=](const Tensor&,Inputs in) {
                    return residual(name,in[0],channels,side);
                },boundary);
            } else if(op=="attention") {
                require(!attended && side==64 && channels==512,"invalid VAE attention");
                attended=true;
                x=graph.add({x},[=](const Tensor&,Inputs in) {
                    auto h=norm(name+".group_norm",in[0],side,1e-6f,false);
                    return add(attention(name,h,h,1,1),in[0]);
                });
            } else {
                require(op=="upsample" && attended && side<512,"invalid VAE resize");
                x=graph.add({x},[=](const Tensor&,Inputs in) {
                    return upsample(name,in[0],side);
                },true);
                side*=2;
            }
        }
        graph.compile();
    }
    bool advance(State& state,Tensor latent) { return graph.advance(state,latent); }
    Tensor decode(Tensor latent) { return graph.run(latent); }
};
}
