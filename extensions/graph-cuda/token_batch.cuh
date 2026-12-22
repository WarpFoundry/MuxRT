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

// The grid spans the longest request. Each second plane follows only
// the rows owned by this request, including short prefill tails.
__global__ void batch_residual(const __grid_constant__ TokenBatch batch,const B* scale,int n,float eps) {
    auto row=batch.get();
    if (blockIdx.x<row.count)
        muxrt::cuda::bf16_detail::residual_block(row.x,row.other,scale,row.y,n,eps,row.count);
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

__global__ void batch_rotate(const __grid_constant__ TokenBatch batch,const B* c,const B* s,int width,int head,int n) {
    auto row=batch.get();
    int offset=row.first*width;
    rotate_block(row.x,c+offset,s+offset,row.y,width,head,n,row.count*n);
}

__global__ void batch_element(const __grid_constant__ TokenBatch batch,Op op,int n) {
    auto row=batch.get();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<row.count*n) row.y[i]=__float2bfloat16(element(op,row.x,row.other,i));
}

static bool token_batchable(const Instruction& inst,bool matrix) {
    if (!matrix && (!inst.append || inst.axis!=Axis::rows)) return false;
    switch (inst.op) {
        case Op::norm: case Op::residual_rms: case Op::rotary: case Op::rms_rotary:
        case Op::add: case Op::mul: case Op::relu: case Op::silu: case Op::silu_mul:
            return true;
        default: return false;
    }
}

static TensorBatch token_batch(const Instruction& inst,size_t limit,bool matrix) {
    using Binding=panels::ScatteredRows;
    return {limit, [matrix,inst](const auto& f,const TensorSpec& out) -> std::optional<Shape> {
        if (inst.omitted(f)) return {};
        // The matrix binding stores one descriptor per request, independent of length.
        if (!matrix && out.shape()[0]>Binding::per_request) return {};
        return Shape{};
    }, [inst](const std::vector<TensorBatch::Row>& batch) {
        int extent=0, n=inst.shape[1];
        bool aligned=true;
        auto& args=inst.args;
        auto rows=muxrt::cuda::bind_requests<Binding::requests>(batch,[&](const auto& row) {
            int count=row.output.shape()[0], first=inst.append ? row.frame.position : 0;
            extent=std::max(extent,count);
            const B* x=args[0].get(row.frame,first,inst.last_only);
            auto* y=static_cast<B*>(row.destination);
            bool binary=inst.op==Op::residual_rms || (args.size()==2 && inst.op!=Op::norm);
            const B* other=binary ? args[1].get(row.frame,first,inst.last_only) : nullptr;
            aligned=aligned && ((uintptr_t(x)|uintptr_t(y))&7)==0;
            return TokenSlice{x,other,y,first,count};
        });
        dim3 grid((extent*n+255)/256,1,batch.size());
        if (inst.op==Op::residual_rms) {
            grid.x=extent;
            batch_residual<<<grid,32>>>(rows,args[2].weight,n,inst.eps);
        } else if (inst.op==Op::norm) {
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
            batch_rotate<<<grid,256>>>(rows,args[1].weight,args[2].weight,args[1].shape[1],inst.width,n);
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

// Paged attention keeps each request's visible extent and directories local
// to its grid slice. No concatenation or new device allocation is needed.
struct AttentionSlice {
    const B* q;
    TokenRows<B> k,v;
    B* out;
    int first,rows;
};
using AttentionBatch=muxrt::cuda::RequestRows<AttentionSlice,panels::ScatteredRows::requests>;

template<int Queries,bool Sdpa=false>
__global__ void batch_attention(const __grid_constant__ AttentionBatch batch,int n,int kv,int width,int stride) {
    auto row=batch.get();
    if (blockIdx.y*Queries>=row.rows) return;
    attention_block<Queries,0,0,0,Sdpa>(row.q,row.k,row.v,row.out,n,kv,width,row.first,stride);
}

static TensorBatch attention_batch(const Instruction& inst,size_t limit) {
    return {limit, [inst](const auto& f,const TensorSpec&) -> std::optional<Shape> {
        if (inst.omitted(f)) return {};
        return Shape{};
    }, [inst](const std::vector<TensorBatch::Row>& batch) {
        constexpr auto capacity=panels::ScatteredRows::requests;
        require(!batch.empty() && batch.size()<=capacity,"invalid attention batch");
        int n=inst.shape[1], kv=inst.args[1].shape[1], width=inst.width;
        // Reconstruct each original phase's launch geometry before merging.
        // The executor joins at most two phases and never aliases their pages.
        struct Profile {
            int requests=0, end=0, tail=0, warps=-1;
            const TensorBatch::Row* row=nullptr;
        } profiles[2];
        for (const auto& row:batch) {
            auto& profile=profiles[row.stage!=batch.front().stage];
            ++profile.requests;
            profile.row=&row;
            int first=inst.first_row(row.frame),count=row.output.shape()[0];
            int tail=count-grouped_queries(first,count,width);
            if (tail) {
                profile.end=std::max(profile.end,first+count);
                profile.tail=tail;
            }
        }
        for (auto& profile:profiles) if (profile.end)
            profile.warps=tail_warps(width,profile.end,!inst.sdpa && profile.requests==1 ? profile.tail : 0);

        auto launch=[&](int only,int warps) {
            int groups=0,group_end=0,tail=0,tail_end=0;
            AttentionBatch tiles{},tails{};
            int tiled_requests=0,tail_requests=0;
            int local_tiles[2]{},local_tails[2]{};
            // Compact the two grids independently. A partial tile participates
            // only in the tail grid, without reading another request's KV pages.
            for (const auto& row:batch) {
                int side=row.stage!=batch.front().stage;
                if (only>=0 && side!=only) continue;
                const auto& f=row.frame;
                int first=inst.first_row(f), count=row.output.shape()[0], end=first+count;
                int grouped=grouped_queries(first,count,width);
                auto q=inst.args[0].get(f,first,inst.last_only);
                auto k=TokenRows<B>::paged(f.input(inst.args[1].input),end);
                auto v=TokenRows<B>::paged(f.input(inst.args[2].input),end);
                auto out=static_cast<B*>(row.destination);
                if (grouped) {
                    ++local_tiles[side];
                    groups=std::max(groups,grouped/8);
                    group_end=std::max(group_end,first+grouped);
                    tiles.rows[tiled_requests++]={q,k,v,out,first,grouped};
                }
                if (grouped<count) {
                    ++local_tails[side];
                    tail=std::max(tail,count-grouped);
                    tail_end=std::max(tail_end,end);
                    tails.rows[tail_requests++]={q+grouped*n,k,v,out+grouped*n,first+grouped,count-grouped};
                }
            }
            if (groups) {
                int stride=group_end+2;
                auto kernel=inst.sdpa ? batch_attention<8,true> : batch_attention<8>;
                kernel<<<dim3(n/width,groups,tiled_requests),256,8*stride*sizeof(float)>>>(
                    tiles,n,kv,width,stride);
                check(cudaGetLastError());
            }
            if (tail) {
                auto kernel=inst.sdpa ? batch_attention<1,true> : batch_attention<1>;
                kernel<<<dim3(n/width,tail,tail_requests),32*warps,tail_end*sizeof(float)>>>(
                    tails,n,kv,width,tail_end);
                check(cudaGetLastError());
            }
            if (inst.measure) for (const auto& row:batch) {
                int side=row.stage!=batch.front().stage;
                if (only>=0 && side!=only) continue;
                const auto& f=row.frame;
                int count=row.output.shape()[0], grouped=grouped_queries(f.position,count,width);
                int tiles=grouped ? tiled_requests : 0, tails=grouped<count ? tail_requests : 0;
                int peak=std::max(tiles,tails);
                Json work={{"node",inst.index},{"rows",count},{"columns",n},
                    {"rhs_pages",f.input(inst.args[1].input).history()->count()},
                    {"storage_bytes",row.output.bytes()},{"token_requests",peak>1 ? peak : 0},
                    {"attention_tile_requests",tiles},{"attention_tail_requests",tails}};
                if (tiles>local_tiles[side]) work["attention_tile_local"]=local_tiles[side];
                if (tails>local_tails[side]) work["attention_tail_local"]=local_tails[side];
                f.record_work(std::move(work));
            }
        };
        int a=profiles[0].warps,b=profiles[1].warps;
        // Tile-only profiles impose no constraint on the tail grid.
        if (a && b && (a==b || a<0 || b<0)) {
            launch(-1,std::max(a,b));
        } else {
            for (int i=0;i<2;++i) {
                const auto& p=profiles[i];
                if (p.requests==1) inst.launch(p.row->frame,p.row->output,p.row->destination);
                else if (p.requests) launch(i,p.warps);
            }
        }
    }};
}
