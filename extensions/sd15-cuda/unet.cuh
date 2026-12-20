#pragma once
#include "layers.cuh"

namespace sd15 {
namespace ops {
__global__ void timestep(half* x,int t) {
    int i=threadIdx.x;
    float angle=t*expf(-logf(10000.f)*i/160.f);
    x[i]=__float2half(cosf(angle));
    x[i+160]=__float2half(sinf(angle));
}

// Match the FP16 rounding boundaries between classifier-free guidance,
// predicted clean sample, direction and final scheduler update.
__global__ void update(half* x,const half* pred,float guidance,float alpha,float prev) {
    int i=blockIdx.x*256+threadIdx.x;
    half delta=pred[i+16384]-pred[i];
    half eps=__hadd(pred[i],__float2half(float(delta)*guidance));
    half diff=__hsub(x[i],__float2half(sqrtf(1-alpha)*float(eps)));
    half clean=__float2half(float(diff)/sqrtf(alpha));
    x[i]=__hadd(__float2half(sqrtf(prev)*float(clean)),__float2half(sqrtf(1-prev)*float(eps)));
}

__global__ void scale_latent(const half* x,half* y) {
    int i=blockIdx.x*256+threadIdx.x;
    y[i]=__float2half(float(x[i])/0.18215f);
}
}

class UNet : public Layers {
    Tensor transformer(const string& name,Tensor x,int side,Tensor context) {
        auto y=conv(name+".proj_in",norm(name+".norm",x,side,1e-6f,false),x.c);
        string block=name+".transformer_blocks.0.";
        auto q=norm(block+"norm1",y,0,1e-5f);
        y=add(attention(block+"attn1",q,q,8,2),y);
        q=norm(block+"norm2",y,0,1e-5f);
        y=add(attention(block+"attn2",q,context,8,2),y);
        auto gate=linear(block+"ff.net.0.proj",norm(block+"norm3",y,0,1e-5f),8*x.c);
        auto ff=make(x.rows,4*x.c);
        if(arena) ops::geglu<<<ops::blocks(ff.size()),256>>>(gate.ptr(),ff.ptr(),ff.c,ff.size());
        y=add(linear(block+"ff.net.2",ff,x.c),y);
        return add(conv(name+".proj_out",y,x.c),x);
    }
    Tensor embedding(int t) {
        auto time=make(1,320);
        if(arena) ops::timestep<<<1,160>>>(time.ptr(),t);
        time=activate(linear("time_embedding.linear_1",time,1280));
        return activate(linear("time_embedding.linear_2",time,1280));
    }
    struct Step {
        Tensor latent,context;
        int t;
        float guidance,alpha,prev;
    };
    using Graph=muxrt::execution::BlockGraph<Tensor,Step>;
    using Inputs=Graph::Inputs;
    Graph graph;

    void bind(const Json& config) {
        require(config.at("block_out_channels")==Json({320,640,1280,1280}) &&
                config.at("layers_per_block")==2 &&
                config.at("down_block_types")==Json({"CrossAttnDownBlock2D","CrossAttnDownBlock2D",
                                                     "CrossAttnDownBlock2D","DownBlock2D"}) &&
                config.at("up_block_types")==Json({"UpBlock2D","CrossAttnUpBlock2D",
                                                   "CrossAttnUpBlock2D","CrossAttnUpBlock2D"}),
                "unsupported UNet topology");
        auto channels=config.at("block_out_channels").get<std::vector<int>>();
        int layers=config.at("layers_per_block"),side=64;
        auto time=graph.add({},[this](const Step& s,Inputs){return embedding(s.t);});
        auto x=graph.add({},[this](const Step& s,Inputs) {
            auto paired=make(8192,4);
            if(arena) for(int i=0;i<2;++i)
                check(cudaMemcpyAsync(paired.ptr()+i*16384,s.latent.ptr(),32768,cudaMemcpyDeviceToDevice));
            return conv("conv_in",paired,320,64);
        });
        // Resolve skip edges once. The platform computes their final readers
        // and retains only the live tensor handles at each safe point.
        std::vector<size_t> skips{x};
        int levels=channels.size();
        for(int i=0;i<levels;++i) {
            string name="down_blocks."+std::to_string(i);
            bool attention=config.at("down_block_types").at(i)=="CrossAttnDownBlock2D";
            int out=channels[i];
            for(int j=0;j<layers;++j) {
                auto suffix=std::to_string(j);
                bool sample=j+1==layers && i+1<levels;
                x=graph.add({x,time},[=](const Step& s,Inputs in) {
                    auto y=residual(name+".resnets."+suffix,in[0],out,side,in[1]);
                    return attention ? transformer(name+".attentions."+suffix,y,side,s.context) : y;
                },!sample);
                skips.push_back(x);
                if(sample) {
                    x=graph.add({x},[=](const Step&,Inputs in) {
                        return conv(name+".downsamplers.0.conv",in[0],out,side,2);
                    },true);
                    skips.push_back(x);
                    side/=2;
                }
            }
        }
        x=graph.add({x,time},[=](const Step& s,Inputs in) {
            auto y=residual("mid_block.resnets.0",in[0],1280,side,in[1]);
            y=transformer("mid_block.attentions.0",y,side,s.context);
            return residual("mid_block.resnets.1",y,1280,side,in[1]);
        },true);
        for(int i=0;i<levels;++i) {
            string name="up_blocks."+std::to_string(i);
            bool attention=config.at("up_block_types").at(i)=="CrossAttnUpBlock2D";
            int out=channels[levels-1-i];
            for(int j=0;j<=layers;++j) {
                auto suffix=std::to_string(j);
                require(!skips.empty(),"missing skip activation");
                x=graph.add({x,skips.back()},[this](const Step&,Inputs in) {
                    const auto& a=in[0];
                    const auto& b=in[1];
                    require(a.rows==b.rows,"skip activation mismatch");
                    auto cat=make(a.rows,a.c+b.c);
                    if(arena) ops::concat<<<ops::blocks(cat.size()),256>>>(
                        a.ptr(),b.ptr(),cat.ptr(),a.c,b.c,cat.size());
                    return cat;
                });
                skips.pop_back();
                bool sample=j==layers && i+1<levels;
                bool last=j==layers && i+1==levels;
                x=graph.add({x,time},[=](const Step& s,Inputs in) {
                    auto y=residual(name+".resnets."+suffix,in[0],out,side,in[1]);
                    return attention ? transformer(name+".attentions."+suffix,y,side,s.context) : y;
                },!sample && !last);
                if(sample) {
                    x=graph.add({x},[=](const Step&,Inputs in) {
                        return upsample(name+".upsamplers.0.conv",in[0],side);
                    },true);
                    side*=2;
                }
            }
        }
        require(skips.empty() && side==64,"incomplete UNet topology");
        graph.add({x},[this](const Step& s,Inputs in) {
            auto eps=conv("conv_out",norm("conv_norm_out",in[0],64,1e-5f),4,64);
            if(arena) ops::update<<<64,256>>>(s.latent.ptr(),eps.ptr(),s.guidance,s.alpha,s.prev);
            return s.latent;
        });
        graph.compile();
    }
public:
    using State=Graph::Cursor;
    UNet(Arena& a,const fs::path& root):Layers(a,root/"unet/diffusion_pytorch_model.fp16.safetensors") {
        bind(metadata(root/"unet/config.json"));
    }
    bool advance(State& state,Tensor latent,Tensor context,const Schedule& schedule,
                 int index,int count,float guidance) {
        int t=schedule.at(index,count).t;
        if(!graph.advance(state,{latent,context,t,guidance,schedule.alpha[t],
                                 schedule.alpha[std::max(0,t-1000/count)]})) return false;
        state.take();
        return true;
    }
    void step(Tensor latent,Tensor context,const Schedule& schedule,int index,int count,float guidance) {
        State state;
        while(!advance(state,latent,context,schedule,index,count,guidance)) {}
    }
};
}
