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
public:
    UNet(Arena& a,const fs::path& root):Layers(a,root/"unet/diffusion_pytorch_model.fp16.safetensors") {}

    // The request owns every live activation, including the skip stack.
    // Only the final block commits the DDIM update to the latent.
    struct State {
        int block=0, side=64;
        Tensor x{}, time{};
        std::vector<Tensor> skips;
    };
    bool advance(State& state,Tensor latent,Tensor context,const Schedule& schedule,
                 int index,int count,float guidance) {
        auto& [block,side,x,time,skips]=state;
        constexpr int channels[]={320,640,1280,1280};
        int t=schedule.at(index,count).t;
        if(block==0) {
            time=embedding(t);
            auto paired=make(8192,4);
            if(arena) for(int i=0;i<2;++i)
                check(cudaMemcpyAsync(paired.ptr()+i*16384,latent.ptr(),32768,cudaMemcpyDeviceToDevice));
            x=conv("conv_in",paired,320,side);
            skips.push_back(x);
        }
        if(block<8) {
            int i=block/2, j=block%2;
            string name="down_blocks."+std::to_string(i);
            auto suffix=std::to_string(j);
            x=residual(name+".resnets."+suffix,x,channels[i],side,time);
            if(i!=3) x=transformer(name+".attentions."+suffix,x,side,context);
            skips.push_back(x);
            if(j==1 && i<3) {
                x=conv(name+".downsamplers.0.conv",x,x.c,side,2);
                skips.push_back(x);
                side/=2;
            }
        } else if(block==8) {
            x=residual("mid_block.resnets.0",x,1280,side,time);
            x=transformer("mid_block.attentions.0",x,side,context);
            x=residual("mid_block.resnets.1",x,1280,side,time);
        } else {
            int i=(block-9)/3, j=(block-9)%3;
            string name="up_blocks."+std::to_string(i);
            auto skip=skips.back();
            skips.pop_back();
            require(x.rows==skip.rows,"skip activation mismatch");
            auto cat=make(x.rows,x.c+skip.c);
            if(arena) ops::concat<<<ops::blocks(cat.size()),256>>>(
                x.ptr(),skip.ptr(),cat.ptr(),x.c,skip.c,cat.size());
            auto suffix=std::to_string(j);
            x=residual(name+".resnets."+suffix,cat,channels[3-i],side,time);
            if(i) x=transformer(name+".attentions."+suffix,x,side,context);
            if(j==2 && i<3) {
                x=upsample(name+".upsamplers.0.conv",x,side);
                side*=2;
            }
        }
        if(++block<21) return false;
        auto eps=conv("conv_out",norm("conv_norm_out",x,64,1e-5f),4,64);
        if(arena) ops::update<<<64,256>>>(latent.ptr(),eps.ptr(),guidance,
            schedule.alpha[t],schedule.alpha[std::max(0,t-1000/count)]);
        state=State{};
        return true;
    }
    void step(Tensor latent,Tensor context,const Schedule& schedule,int index,int count,float guidance) {
        State state;
        while(!advance(state,latent,context,schedule,index,count,guidance)) {}
    }
};
}
