#pragma once
#include "ops.cuh"
#include <memory>

namespace sd15 {
// The scheduler grants a single fixed arena. Tensor copies share slices,
// including UNet skip connections. Recycle on the same ordered CUDA stream.
class Arena {
    half* base=nullptr;
    // Shape inspection runs the same first-fit allocator with null device
    // addresses. Shared ownership still releases each range at its last use.
    static constexpr size_t ceiling=1536ULL<<19; // half elements
    size_t high=0;
    std::map<size_t,size_t> free{{0,ceiling}};
    void release(size_t at,size_t n) {
        auto it=free.lower_bound(at);
        if(it!=free.end() && at+n==it->first) {
            n+=it->second;
            it=free.erase(it);
        }
        if(it!=free.begin()) {
            auto prev=std::prev(it);
            if(prev->first+prev->second==at) {
                prev->second+=n;
                return;
            }
        }
        free.emplace(at,n);
    }
public:
    size_t bytes() const {
        constexpr size_t granule=32ULL<<20;
        return std::min(ceiling*sizeof(half),((high*sizeof(half)+granule-1)/granule+1)*granule);
    }
    void init(void* ptr) {
        require(!base && high && free.size()==1 && free.at(0)==ceiling,"live inspection slices");
        base=static_cast<half*>(ptr);
        free.at(0)=bytes()/sizeof(half);
    }
    explicit operator bool() const {return base!=nullptr;}
    std::shared_ptr<half> take(size_t count) {
        size_t n=(count+127)/128*128;
        for(auto it=free.begin();it!=free.end();++it) {
            size_t at=it->first,size=it->second;
            if(size<n) continue;
            free.erase(it);
            if(size>n) free.emplace(at+n,size-n);
            high=std::max(high,at+n);
            return {base ? base+at : nullptr,[this,at,n](half*) {release(at,n);}};
        }
        throw std::runtime_error("SD 1.5 workspace exhausted");
    }
};

struct Tensor {
    std::shared_ptr<half> data;
    int rows,c;
    int size() const {return rows*c;}
    half* ptr() const {return data.get();}
};

class Layers {
    Weights weights;
    std::map<string,half*> kernels;
    void multiply(const half* x,const half* w,half* y,const half* b,int m,int n,int k) {
        if(k%8) ops::small<<<ops::blocks(m*n),256>>>(x,w,y,b,m*n,n,k);
        else ops::product<<<dim3((n+63)/64,(m+63)/64),128>>>(x,w,y,b,m,n,k,k,k,n,0,0,0,1.f);
    }
protected:
    Arena& arena;
    Tensor make(int rows,int c) {return {arena.take(rows*c),rows,c};}
    Tensor linear(const string& name,Tensor x,int out,bool bias=true) {
        auto w=weights(name+".weight",{out,x.c});
        auto b=bias ? weights(name+".bias",{out}) : nullptr;
        auto y=make(x.rows,out);
        if(arena) multiply(x.ptr(),w,y.ptr(),b,x.rows,out,x.c);
        return y;
    }
    Tensor conv(const string& name,Tensor x,int out,int side=0,int stride=1) {
        int k=side ? 3 : 1;
        auto w=weights(name+".weight",{out,x.c,k,k});
        auto b=weights(name+".bias",{out});
        auto y=make(x.rows/(stride*stride),out);
        if(!side) {
            if(arena) multiply(x.ptr(),w,y.ptr(),b,y.rows,out,x.c);
            return y;
        }
        int in=x.c*9;
        auto& packed=kernels[name];
        if(!packed) {
            auto tmp=arena.take(in*out);
            if(arena) {
                ops::reorder<<<ops::blocks(in*out),256>>>(w,tmp.get(),x.c,in*out);
                packed=const_cast<half*>(w);
                check(cudaMemcpyAsync(packed,tmp.get(),in*out*sizeof(half),cudaMemcpyDeviceToDevice));
            }
        }
        int chunk=std::min(y.rows,std::max(1,(32<<20)/in));
        auto col=arena.take(chunk*in);
        if(!arena) return y;
        for(int i=0;i<y.rows;i+=chunk) {
            int n=std::min(chunk,y.rows-i);
            if(x.c==4) ops::patches<4><<<ops::blocks(n*in/4),256>>>(x.ptr(),col.get(),x.c,side,stride,i,n*in/4);
            else ops::patches<8><<<ops::blocks(n*in/8),256>>>(x.ptr(),col.get(),x.c,side,stride,i,n*in/8);
            multiply(col.get(),packed,y.ptr()+i*out,b,n,out,in);
        }
        return y;
    }
    Tensor norm(const string& name,Tensor x,int side,float eps,bool act=true) {
        auto w=weights(name+".weight",{x.c}),b=weights(name+".bias",{x.c});
        auto y=make(x.rows,x.c);
        if(arena) {
            if(side) ops::group<<<32*(x.rows/(side*side)),256>>>(x.ptr(),y.ptr(),w,b,side*side,x.c,eps,act);
            else clip::layernorm<<<x.rows,256>>>(x.ptr(),y.ptr(),w,b,x.c,eps);
        }
        return y;
    }
    Tensor add(Tensor x,Tensor skip) {
        require(x.c==skip.c && x.size()%skip.size()==0,"residual mismatch");
        if(arena) ops::add<<<ops::blocks(x.size()),256>>>(x.ptr(),skip.ptr(),x.size(),skip.size());
        return x;
    }
    Tensor activate(Tensor x) {
        if(arena) ops::silu<<<ops::blocks(x.size()),256>>>(x.ptr(),x.size());
        return x;
    }
    Tensor residual(const string& name,Tensor x,int out,int side,Tensor time={}) {
        auto y=conv(name+".conv1",norm(name+".norm1",x,side,time.rows ? 1e-5f : 1e-6f),out,side);
        if(time.rows) y=add(y,linear(name+".time_emb_proj",time,out));
        y=conv(name+".conv2",norm(name+".norm2",y,side,time.rows ? 1e-5f : 1e-6f),out,side);
        return add(y,x.c==out ? x : conv(name+".conv_shortcut",x,out));
    }
    Tensor upsample(const string& name,Tensor x,int side) {
        auto y=make(x.rows*4,x.c);
        if(arena) ops::up<<<ops::blocks(y.size()),256>>>(x.ptr(),y.ptr(),x.c,side,y.size());
        return conv(name,y,x.c,side*2);
    }
    Tensor attention(const string& name,Tensor x,Tensor context,int heads,int batch) {
        auto q=linear(name+".to_q",x,x.c,heads==1);
        auto k=linear(name+".to_k",context,x.c,heads==1);
        auto v=linear(name+".to_v",context,x.c,heads==1);
        int m=x.rows/batch,n=context.rows/batch,d=x.c/heads,pad=(n+7)/8*8;
        auto y=make(x.rows,x.c);
        {
            auto vt=make(batch*x.c,pad);
            if(arena) ops::transpose<<<ops::blocks(vt.size()),256>>>(v.ptr(),vt.ptr(),n,pad,x.c,vt.size());
            auto score=make(heads*m,pad);
            if(arena) for(int b=0;b<batch;b++) {
                ops::product<<<dim3((n+63)/64,(m+63)/64,heads),128>>>(
                    q.ptr()+b*m*x.c,k.ptr()+b*n*x.c,score.ptr(),nullptr,
                    m,n,d,x.c,x.c,pad,d,d,m*pad,1.f/std::sqrt(float(d)));
                ops::softmax<<<heads*m,256>>>(score.ptr(),n,pad);
                ops::product<<<dim3((d+63)/64,(m+63)/64,heads),128>>>(
                    score.ptr(),vt.ptr()+b*pad*x.c,y.ptr()+b*m*x.c,nullptr,
                    m,d,pad,pad,pad,x.c,m*pad,d*pad,d,1.f);
            }
        }
        return linear(name+".to_out.0",y,x.c);
    }
public:
    Layers(Arena& a,const fs::path& path):weights(path),arena(a){}
    size_t parameter_bytes() const {return weights.packed_bytes();}
    template<class Allocate> void load(Allocate alloc) {weights.load(alloc);}
};
}
