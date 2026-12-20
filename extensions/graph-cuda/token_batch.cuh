// Included in namespace graph after instruction validation. The node fixes
// channel counts and weights. Sequence position and length belong to the row.
#pragma once
struct TokenSlice {
    const B* x;
    const B* other;
    B* y;
    int first, count;
};
using TokenBatch=muxrt::cuda::RequestRows<TokenSlice,panels::ScatteredRows::requests>;

template<bool Packed>
__global__ void batch_rms(const __grid_constant__ TokenBatch batch,const B* scale,
                          int groups,int features,float eps) {
    auto row=batch.get();
    if (blockIdx.x<row.count*groups)
        muxrt::cuda::bf16_detail::rms_block<Packed>(row.x,scale,row.y,features,eps);
}

template<int Width>
__global__ void batch_rms_rotary(const __grid_constant__ TokenBatch batch,const B* scale,
                                 const B* c,const B* s,int heads,float eps) {
    auto row=batch.get();
    if (blockIdx.x<row.count*heads) {
        int offset=row.first*Width;
        rms_rotary_block<Width>(row.x,scale,c+offset,s+offset,row.y,heads,eps);
    }
}

__global__ void batch_rotate(const __grid_constant__ TokenBatch batch,const B* c,const B* s,int width,int n) {
    auto row=batch.get();
    int offset=row.first*width;
    rotate_block(row.x,c+offset,s+offset,row.y,width,n,row.count*n);
}

__global__ void batch_element(const __grid_constant__ TokenBatch batch,Op op,int n) {
    auto row=batch.get();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<row.count*n) row.y[i]=__float2bfloat16(element(op,row.x,row.other,i));
}

static bool token_batchable(const Instruction& inst) {
    if (!inst.append || inst.axis!=Axis::rows) return false;
    switch (inst.op) {
        case Op::norm: case Op::rotary: case Op::rms_rotary:
        case Op::add: case Op::mul: case Op::relu: case Op::silu: case Op::silu_mul:
            return true;
        default: return false;
    }
}

static TensorBatch token_batch(const Instruction& inst,size_t limit) {
    using Binding=panels::ScatteredRows;
    return {limit, [](const auto&,const TensorSpec& out) -> std::optional<Shape> {
        if (out.shape()[0]>Binding::per_request) return {};
        return Shape{};
    }, [inst](const std::vector<TensorBatch::Row>& batch) {
        int extent=0, n=inst.shape[1];
        bool aligned=true;
        auto& args=inst.args;
        auto rows=muxrt::cuda::bind_requests<Binding::requests>(batch,[&](const auto& row) {
            int count=row.output.shape()[0], first=row.frame.position;
            extent=std::max(extent,count);
            const B* x=args[0].get(row.frame,first,inst.last_only);
            auto* y=static_cast<B*>(row.destination);
            const B* other=args.size()==2 && inst.op!=Op::norm ? args[1].get(row.frame,first,inst.last_only) : nullptr;
            aligned=aligned && ((uintptr_t(x)|uintptr_t(y))&7)==0;
            return TokenSlice{x,other,y,first,count};
        });
        dim3 grid((extent*n+255)/256,1,batch.size());
        if (inst.op==Op::norm) {
            int features=inst.width ? inst.width : n;
            auto* scale=args[1].weight;
            grid.x=extent*(n/features);
            auto kernel=aligned && !(uintptr_t(scale)&7) && features%4==0 && features<=1024 ?
                        batch_rms<true> : batch_rms<false>;
            kernel<<<grid,32>>>(rows,scale,n/features,features,inst.eps);
        } else if (inst.op==Op::rms_rotary) {
            grid.x=extent*(n/inst.width);
            auto kernel=inst.width==64 ? batch_rms_rotary<64> : batch_rms_rotary<128>;
            kernel<<<grid,32>>>(rows,args[1].weight,args[2].weight,args[3].weight,n/inst.width,inst.eps);
        } else if (inst.op==Op::rotary) {
            batch_rotate<<<grid,256>>>(rows,args[1].weight,args[2].weight,args[1].shape[1],n);
        } else {
            batch_element<<<grid,256>>>(rows,inst.op,n);
        }
        check(cudaGetLastError());
        if (inst.measure) for (const auto& row:batch)
            row.frame.record_work({{"node",inst.index},{"rows",row.output.shape()[0]},
                {"columns",n},{"rhs_pages",0},{"storage_bytes",row.output.bytes()},
                {"token_requests",batch.size()}});
    }};
}
