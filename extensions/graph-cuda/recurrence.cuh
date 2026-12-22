// FP32 matrix recurrence. The transaction owns one value per layer. Its
// leading matrix is the only input to the next turn. The suffix holds this
// turn's readouts until the ordinary BF16 graph output has been published.
#pragma once
namespace graph {
struct DeltaShape {
    int width, heads, columns, repeat;
    uint64_t elements() const { return uint64_t(width)*columns; }
    static DeltaShape validate(const std::vector<Operand>& args,const Shape& shape,int width) {
        require(args.size()==5 && width>0 && width<=128 &&
                std::none_of(args.begin(),args.end(),[](const auto& a){ return a.weight; }),
                "expected five dynamic matrix recurrence operands");
        const auto& q=args[0].shape;
        const auto& gate=args[3].shape;
        require(q==args[1].shape && q[0]==shape[0] && q[1]%width==0 &&
                args[2].shape==shape && gate==args[4].shape && gate[0]==shape[0] &&
                shape[1]%gate[1]==0 && gate[1]%(q[1]/width)==0,
                "incompatible matrix recurrence heads");
        return {width,int(gate[1]),int(shape[1]),int(gate[1]/(q[1]/width))};
    }
};

// Each warp owns one value channel. Inputs contain prepared query/key,
// value, multiplicative decay and delta gain. No model conventions here.
__global__ void delta_scan(DeltaShape s,const B* q,const B* k,const B* v,
                           const B* decay,const B* gain,const float* prior,
                           float* dst,int rows) {
    int lane=threadIdx.x%32;
    int col=blockIdx.x*4+threadIdx.x/32;
    if (col>=s.columns) return;
    int head=col/(s.columns/s.heads);
    int base=col*s.width;
    float state[4]={};
    for (int i=0;i<4;++i) {
        int d=32*i+lane;
        if (prior && d<s.width) state[i]=prior[base+d];
    }
    for (int t=0;t<rows;++t) {
        int h=t*s.heads+head, offset=(h/s.repeat)*s.width;
        float sum=0, keys[4]={};
        for (int i=0;i<4;++i) {
            int d=32*i+lane;
            if (d>=s.width) continue;
            keys[i]=float(k[offset+d]);
            state[i]*=float(decay[h]);
            sum=fmaf(state[i],keys[i],sum);
        }
        for (int n=16;n;n/=2) sum+=__shfl_xor_sync(0xffffffff,sum,n);
        float delta=float(gain[h])*(float(v[t*s.columns+col])-sum);
        sum=0;
        for (int i=0;i<4;++i) {
            int d=32*i+lane;
            if (d>=s.width) continue;
            state[i]=fmaf(keys[i],delta,state[i]);
            sum=fmaf(state[i],float(q[offset+d]),sum);
        }
        for (int n=16;n;n/=2) sum+=__shfl_xor_sync(0xffffffff,sum,n);
        if (!lane) dst[s.width*s.columns+t*s.columns+col]=sum;
    }
    for (int i=0;i<4;++i) {
        int d=32*i+lane;
        if (d<s.width) dst[base+d]=state[i];
    }
}

__global__ void delta_output(const float* src,B* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=B(src[i]);
}

template<class Block>
static void bind_delta(TensorRegistry& registry, Prefix& prefix, Json& lowered,
                       std::map<string,uint64_t>& scratch,std::map<string,uint64_t>& recurrent,
                       size_t index,const Shape& shape,const std::vector<Operand>& args,
                       int width,std::vector<string>& inputs,uint32_t limit,Block block) {
    auto s=DeltaShape::validate(args,shape,width);
    auto id="matrix"+std::to_string(index);
    bool append=prefix.phase=="append", replay=prefix.phase=="replay";
    auto rows=append ? std::max(1u,limit) : shape[0];
    auto bytes=sizeof(float)*(s.elements()+rows*s.columns);
    lowered.push_back({{"id",id},{"op",id},{"inputs",inputs},{"reads",Json::array()}});
    if (append) {
        lowered.back()["reads"]={id};
        lowered.back()["write"]=id;
        prefix.states[id]={{"group",prefix.groups.size()},{"recovery","replay"}};
        prefix.groups.push_back({{"kind","recurrent"},{"layers",1},{"dtype","f32"},
            {"bytes_per_token",0},{"bytes_per_seq",bytes},{"format","delta-v1-"+id}});
        recurrent.emplace(id,BufferArena::charge(bytes));
    } else scratch[id]=BufferArena::charge(bytes);
    registry.add(id,"",[=](const ShapeContext& c) {
        auto n=append ? block(c.request,c.position) : rows;
        return TensorSpec(DType::F32,c.domain,{width+n,uint64_t(s.columns)});
    },{{"cuda.delta",[](auto&,auto&){return true;},
        [=](const TensorModel::Frame& f,const TensorSpec& spec,void* dst) {
            const float* prior=nullptr;
            if (append && f.position) {
                const auto& last=f.state(0);
                require(last && last->spec().dtype()==DType::F32 &&
                        last->spec().bytes()>=sizeof(float)*s.elements(),"missing matrix state");
                prior=static_cast<const float*>(last->data());
            }
            int count=replay ? f.position+1 : spec.shape()[0]-width;
            delta_scan<<<(s.columns+3)/4,128>>>(s,args[0].get(f,0),args[1].get(f,0),
                args[2].get(f,0),args[3].get(f,0),args[4].get(f,0),prior,static_cast<float*>(dst),count);
            check(cudaGetLastError());
        }}});
    inputs={id};
}
}
