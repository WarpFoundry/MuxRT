#pragma once
#include "ops.cuh"

namespace whisper {
class Network {
    Weights w;
    audio::Features features;
    half *x,*tmp,*q,*k,*v,*z,*wide,*scores,*vt;
    uint8_t* mask;
    ops::Best* best;
    struct Cache {half *self_k,*self_v,*cross_k,*cross_v;};
    Cache cache[4];

    static void linear(const half* a,Linear weights,half* y,int m,int n=384,int in=384) {
        if(m==1) ops::matvec<<<n/8,256>>>(a,weights,y,in);
        else ops::product<<<dim3((n+63)/64,(m+63)/64),128>>>(
            a,weights.w,y,weights.b,m,n,in,in,in,n,0,0,0,1.f);
    }
    static void norm(const half* a,Linear weights,half* y,int m) {
        ops::layernorm<<<m,256>>>(a,y,weights.w,weights.b,384,1e-5f);
    }
    void residual(const half* a,Linear weights,int m,int in=384) {
        linear(a,weights,tmp,m,384,in);
        ops::add<<<ops::blocks(m*384),256>>>(x,tmp,m*384,m*384);
    }
    void feed_forward(const Block& layer,int m) {
        norm(x,layer.norm,tmp,m);
        linear(tmp,layer.fc1,wide,m,1536);
        ops::gelu<<<ops::blocks(m*1536),256>>>(wide,m*1536);
        residual(wide,layer.fc2,m,1536);
    }
    void attend(const Attention& layer,half* keys,half* values,int length,bool append) {
        norm(x,layer.norm,tmp,1);
        linear(tmp,layer.q,q,1);
        if(append) {
            linear(tmp,layer.k,keys+(length-1)*384,1);
            linear(tmp,layer.v,values+(length-1)*384,1);
        }
        ops::score<<<dim3((length+7)/8,6),256>>>(q,keys,scores,length);
        ops::softmax<<<6,256>>>(scores,length,length);
        if (append) ops::weighted<false><<<48,256>>>(scores,values,z,length);
        else ops::weighted<true><<<48,256>>>(scores,values,z,length);
        residual(z,layer.out,1);
    }
    static constexpr int mask_size=2*51865;
    template<class Allocate> void allocate(Allocate alloc) {
        constexpr int size=1500*384;
        auto take=[&](size_t n){return static_cast<half*>(alloc(n*2,"activation"));};
        x=take(2*size);tmp=take(size);q=take(size);k=take(size);v=take(size);z=take(size);
        wide=take(4*size);scores=take(6*1500*1504);vt=take(1504*384);
        w.allocate(alloc);
        features.allocate(alloc);
        for(auto& c:cache) c={take(448*384),take(448*384),take(size),take(size)};
        mask=static_cast<uint8_t*>(alloc(mask_size,"vocabulary"));
        best=static_cast<ops::Best*>(alloc(ops::tiles*sizeof(ops::Best),"selection"));
    }
public:
    explicit Network(const fs::path& root):w(root),features(root) {}
    size_t inspect_bytes() {
        size_t total=0;
        allocate([&](size_t n,const char*) -> void* {total+=n;return nullptr;});
        return total;
    }
    template<class Allocate> void load(Allocate alloc) {
        allocate(alloc);
        w.upload(reinterpret_cast<float*>(scores),1<<20);
        features.upload();
        std::vector<uint8_t> suppressed(mask_size);
        for(int id:w.suppress) suppressed[id]=suppressed[51865+id]=1;
        for(int id:w.begin) suppressed[id]=1;
        check(cudaMemcpy(mask,suppressed.data(),suppressed.size(),cudaMemcpyHostToDevice));
    }

    void encode(const std::vector<uint8_t>& pcm) {
        constexpr int m=1500,c=384;
        features.run(pcm,tmp);
        ops::windows<<<ops::blocks(3000*240),256>>>(tmp,wide,80,1,3000*240);
        linear(wide,w.conv1,x,3000,c,240);
        ops::gelu<<<ops::blocks(3000*c),256>>>(x,3000*c);
        ops::windows<<<ops::blocks(m*c*3),256>>>(x,wide,c,2,m*c*3);
        linear(wide,w.conv2,x,m,c,c*3);
        ops::gelu<<<ops::blocks(m*c),256>>>(x,m*c);
        ops::add<<<ops::blocks(m*c),256>>>(x,w.enc_pos,m*c,m*c);
        for(const auto& layer:w.encoder) {
            const auto& a=layer.self;
            norm(x,a.norm,tmp,m);
            linear(tmp,a.q,q,m);
            linear(tmp,a.k,k,m);
            linear(tmp,a.v,v,m);
            constexpr int padded=1504;
            ops::product<<<dim3(24,24,6),128>>>(q,k,scores,nullptr,m,m,64,c,c,padded,64,64,m*padded,.125f);
            ops::softmax<<<6*m,256>>>(scores,m,padded);
            ops::transpose<<<ops::blocks(padded*c),256>>>(v,vt,m,padded,c,padded*c);
            ops::product<<<dim3(1,24,6),128>>>(scores,vt,z,nullptr,m,64,padded,padded,padded,c,
                                               m*padded,64*padded,64,1.f);
            residual(z,a.out,m);
            feed_forward(layer,m);
        }
        norm(x,w.enc_norm,tmp,m);
        for(int i=0;i<4;i++) {
            linear(tmp,w.decoder[i].cross.k,cache[i].cross_k,m);
            // Reuse channel-major cross values for coalesced reads on every token.
            linear(tmp,w.decoder[i].cross.v,v,m);
            ops::transpose<<<ops::blocks(m*c),256>>>(v,cache[i].cross_v,m,m,c,m*c);
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(0));
    }

    int decode(int token,int pos) {
        require(token>=0 && token<51865 && pos>=0 && pos<448,"invalid decoder position or token");
        ops::embed<<<1,384>>>(w.tokens,w.dec_pos,x,token,pos);
        for(int i=0;i<4;i++) {
            auto& layer=w.decoder[i];
            auto& state=cache[i];
            attend(layer.self,state.self_k,state.self_v,pos+1,true);
            attend(layer.cross,state.cross_k,state.cross_v,1500,false);
            feed_forward(layer,1);
        }
        if(pos<3) return -1;
        norm(x,w.dec_norm,tmp,1);
        ops::logits<<<ops::tiles,256>>>(tmp,w.tokens,mask+(pos==3?0:51865),best);
        ops::argmax<<<1,256>>>(best);
        ops::Best result;
        check(cudaGetLastError());
        check(cudaMemcpy(&result,best,sizeof(result),cudaMemcpyDeviceToHost));
        require(std::isfinite(result.score),"nonfinite logits");
        return result.id;
    }
};
}
