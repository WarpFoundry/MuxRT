#include <muxrt/replay_shapes.hpp>
#include <tuple>
#include <initializer_list>
#include <muxrt/launch_profile.hpp>
#include <muxrt/cuda_graph.cuh>
#include "checkpoint.hpp"
#include "ops.cuh"
#include "projection_views.cuh"
#include "scan.cuh"
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
#include "trials/block.cuh"
#endif
#include "parallel.cuh"
#include "operands.cuh"
#ifdef MUXRT_HYBRID_CUBLAS
#include <muxrt/bf16_gemm.cuh>
#include "batched.cuh"
#if __has_include(<cublasLt.h>)
#include <muxrt/bf16_lt.cuh>
#define MUXRT_HYBRID_LT
#endif
#endif
#include <muxrt/greedy_score.cuh>
#include <muxrt/stream_interval.cuh>

namespace hybrid {
// All projection paths use 16-row matrix tiles, even when the recurrent
// state is updated row by row and needs no partial-tile storage.
constexpr unsigned projection_rows=16;
inline void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}


class Decoder final : public llm::Generation {
    Parallel parallel;
#ifdef MUXRT_CAPTURE_OPERANDS
    Operands operands;
#endif
#ifdef MUXRT_CAPTURE_RANKS
    RankedOutput ranks;
#endif
    std::optional<muxrt::cuda::StreamInterval> interval;
    void begin_interval() override {
        if (!interval) interval.emplace();
        interval->begin();
    }
    std::optional<int64_t> finish_interval_ns() override { return interval->finish_ns(); }
    Shape s;
    int scan_blocks=0, attention_blocks=0;
    // Only the aligned ungrouped scan plan uses fused intermediates.
    // One policy covers all windows, partial grants and decode replays.
    bool fused=false;
    bool graph_rounding=false;
    bool streaming=false;
    ProjectionCache projections;
    TiedRows tied;
#ifdef MUXRT_ALIGNED_PREFILL
    bool aligned_scan=false;
#endif
    size_t score_limit=0;
    DecodeInput* input;
    muxrt::cuda::GraphWorkspace workspace;
    std::vector<muxrt::cuda::CapturedGraph> decode;
    muxrt::cuda::ReplayShapes<std::tuple<int,int,bool>,muxrt::cuda::CapturedGraph> prefill;
    #ifdef MUXRT_HYBRID_CUBLAS
    std::optional<muxrt::cuda::Bf16Gemm> gemm;
    #ifdef MUXRT_HYBRID_LT
    std::optional<muxrt::cuda::Bf16Lt> plans;
    #endif
    #endif
    void linear(const B* x,const B* w,B* y,int rows,int n,int k,bool matrix=false) {
        if(!matrix && rows==1 && projections.run(x,w,y,n,k)) return;
        int bulk=0;
        #ifdef MUXRT_HYBRID_CUBLAS
        // The matrix plan can include the last partial tile in the same
        // GEMM. Keep short grants on the explicit fragment reduction.
        if(gemm && n%16==0 && rows>=16) bulk=matrix ? rows : rows/16*16;
        if(bulk) {
            #ifdef MUXRT_HYBRID_LT
            if(!plans->product(w,x,y,n,bulk,k))
            #endif
                gemm->product(w,x,y,n,k,bulk);
        }
        #endif
        if(rows==bulk) return;
        if(matrix) matrix_tail(x+bulk*k,w,y+bulk*n,rows-bulk,n,k);
        else hybrid::linear(x+bulk*k,w,y+bulk*n,rows-bulk,n,k,streaming);
    }
    std::vector<Block> layers;
    const B *embedding,*scale;
    B *scratch,*logits;
    float4* prepared;

    using Choice=muxrt::cuda::greedy::Choice;
    using Pick=muxrt::cuda::greedy::ScoredChoice;
    Pick* selection;
    float* masses;
    struct Branch { const B* weight; B* output; int width; };
    // Only a single row has the same layout before and after concatenation.
    // Both arenas may include padding. Never read through a gap.
    void project(const B* x,int rows,std::initializer_list<Branch> branches,bool contiguous=true,bool matrix=false) {
        // Branch packing must not demote a matrix tile to a scalar
        // reduction when one sibling has a partial output tile.
        bool mixed=matrix;
        for(auto branch:branches) mixed|=branch.width%16!=0;
        auto it=branches.begin();
        while(it!=branches.end()) {
            Branch group=*it++;
            while(contiguous && rows==1 && it!=branches.end() &&
                  group.weight+size_t(group.width)*s.hidden==it->weight &&
                  group.output+group.width==it->output)
                group.width+=(it++)->width;
            linear(x,group.weight,group.output,rows,group.width,s.hidden,mixed);
        }
    }
    void mix(const Block& l,B* x,B* y,B* tmp,int n,int slot,int first,const DecodeInput* step,int live,int original,bool matrix) {
        if(l.state) {
            int space=n;
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
            // Only the original window chooses the recurrence. A grant may
            // need one temporary tile even if it contains just one new row.
            int padded=chunk::grant_rows(original,n,s.taps,s.chunk,s.key,s.value,s.hidden,s.channels);
#ifdef MUXRT_ALIGNED_PREFILL
            if(!aligned_scan) padded=0;
#endif
            if(padded) {
                space=padded;
                if(original>n) tmp=y+original*s.hidden;
            }
#endif
            B *qkv=tmp,*z=qkv+space*s.scan_width(),*a=z+n*s.v(),*b=a+n*s.channels,*out=b+n*s.channels;
            // Pack the narrow control matrices into one GEMM. Each control
            // still sees its own head index with a stride of two head groups.
            bool paired=n>=16 && s.channels%16==0;
            bool overlap=paired && n>=128 && live && parallel.available();
            if(paired) {
                if(overlap) project(x,n,{{l.qkv,qkv,s.packed()},{l.a,a,2*s.channels}},true,matrix);
                else project(x,n,{{l.qkv,qkv,s.packed()},{l.z,z,s.v()},{l.a,a,2*s.channels}},true,matrix);
                b=a+s.channels;
            } else project(x,n,{{l.qkv,qkv,s.packed()},{l.z,z,s.v()},{l.a,a,s.channels},{l.b,b,s.channels}},true,matrix);
            CAPTURE(3,qkv,n,s.packed());
            CAPTURE(paired ? 4 : 5,a,n,2*s.channels);
            B* window=out+n*s.v();
            B* compact=window+n*s.scan_width();
            float4* params=prepared;
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
            // Each slot owns a filtered prefix and its FP32 controls. Only
            // the completed tile advances the matrix state. Convolution
            // history advances once per new row, even on partial grants.
            const int prefix=first%16;
            const bool commit=prefix+n==16 || first%s.chunk+n==original;
            const bool fragment=padded && n<16 && (prefix || !commit);
            if(fragment) {
                require(l.partial && prefix+n<=16,"invalid partial tile");
                B* base=l.partial+slot*(s.partial_bytes()/2);
                window=base+prefix*s.scan_width();
                params=reinterpret_cast<float4*>(base+16*s.scan_width())+prefix*s.channels;
            }
#endif
            int blocks=(s.packed()+127)/128;
            B* history=l.history+slot*s.history();
            float* state=l.state+slot*s.state();
            const bool reset=first==0;
            auto recurrence=[&](cudaStream_t stream) {
                auto prepare=[&](auto layout,auto logmode) {
                    constexpr bool tiled=decltype(layout)::value;
                    const bool grouped=s.key_heads!=s.channels;
                    // Complete rolling windows can publish directly into the expanded scan.
                    const bool direct=grouped && s.taps==4 && n%4==0;
                    B* filtered=grouped && !direct ? compact : window;
                    if(n>=s.taps) {
                        if(s.taps==4 && n%4==0)
                            rolling_window<tiled,4><<<dim3(blocks,n/4),128,0,stream>>>(qkv,history,l.conv,filtered,
                                s.packed(),reset,2*s.key_heads*s.key,s.key,s.channels/s.key_heads);
                        else
                            filter_window<tiled><<<dim3(blocks,n),128,0,stream>>>(qkv,history,l.conv,filtered,
                                s.packed(),s.taps,reset,2*s.key_heads*s.key);
                        save_tail<<<dim3(blocks,s.taps-1),128,0,stream>>>(qkv+(n+1-s.taps)*s.packed(),
                            history,s.packed(),s.taps-1);
                    } else {
                        // Tiled scans reuse qkv as matrix storage after filtering.
                        if(!grouped && original<=n) filtered=window=qkv;
                        filter<<<blocks,128,0,stream>>>(qkv,history,l.conv,s.packed(),s.taps,n,reset,filtered);
                    }
                    if(grouped && !direct) group_queries<<<dim3((s.scan_width()+127)/128,n),128,0,stream>>>(
                        filtered,window,s.key,s.key_heads,s.channels/s.key_heads,s.v());
                    controls<tiled,decltype(logmode)::value><<<n*s.channels,32,0,stream>>>(window,a,b,l.bias,l.log_rate,params,
                        s.channels,s.key,s.value,paired ? s.channels : 0,fused);
                };
                auto scan=[&](auto width) {
                    constexpr int K=decltype(width)::value;
#if defined(MUXRT_TRIAL_PREFILL) || defined(MUXRT_ALIGNED_PREFILL)
                    if constexpr(K==128) {
                        if(padded) {
                            prepare(std::false_type{},std::true_type{});
                            if(fragment) {
                                const B* rows=window-prefix*s.scan_width();
                                const int count=prefix+n;
                                chunk::build<K><<<s.channels,256,0,stream>>>(rows,params-prefix*s.channels,qkv,y,s.channels,s.value,count);
                                chunk::run<K,true><<<s.v()/16,32,0,stream>>>(rows,qkv,y,state,out,s.channels,s.value,count,first==prefix,prefix,commit);
                                return;
                            }
                            chunk::build<K><<<space/16*s.channels,256,0,stream>>>(window,prepared,qkv,y,s.channels,s.value,n);
                            chunk::run<K><<<s.v()/16,32,0,stream>>>(window,qkv,y,state,out,s.channels,s.value,n,reset);
                            return;
                        }
                    }
#endif
                    if constexpr(K!=0) {
                        // Four subgroups per warp. Keep the register footprint
                        // bounded for wide keys and expose at least one block per SM.
                        constexpr int cols=K==128 ? 4 : 1;
                        constexpr int block_cols=8*cols;
                        if(n>=32 && n>=s.taps && s.v()%block_cols==0 &&
                           s.v()/block_cols>=scan_blocks/2 && !(uintptr_t(window)&15)) {
                            prepare(std::true_type{},std::false_type{});
                            subscan<K,8,cols><<<s.v()/block_cols,dim3(32,2),0,stream>>>(window,prepared,
                                state,out,s.channels,s.key,s.value,n,reset);
                            return;
                        }
                    }
                    prepare(std::false_type{},std::false_type{});
                    if constexpr(K!=0) {
                        if(n>=16 && s.v()/16>=scan_blocks) {
                            update<K,4><<<s.v()/16,dim3(32,4),0,stream>>>(window,prepared,
                                state,out,s.channels,s.key,s.value,n,reset);
                            return;
                        }
                    }
                    update<K,1><<<s.v()/4,dim3(32,4),0,stream>>>(window,prepared,
                        state,out,s.channels,s.key,s.value,n,reset);
                };
                switch(s.key) {
                case 64: scan(std::integral_constant<int,64>{}); break;
                case 128: scan(std::integral_constant<int,128>{}); break;
                case 256: scan(std::integral_constant<int,256>{}); break;
                default: scan(std::integral_constant<int,0>{});
                }
            };
            if(overlap) parallel.run(recurrence,[&]{linear(x,l.z,z,n,s.v(),s.hidden,matrix);});
            else recurrence(cudaStreamPerThread);
            if(!live) return;
            CAPTURE(6,z,n,s.v());
            out+=(n-live)*s.v();
            z+=(n-live)*s.v();
            gated_norm<<<live*s.channels,32>>>(out,z,l.scale,s.value,s.eps,fused);
            CAPTURE(7,out,live,s.v());
            linear(out,l.o,y,live,s.hidden,s.v(),matrix);
        } else {
            auto offset=size_t(slot)*s.context*s.k();
            B *q=tmp,*k=l.keys+offset,*v=l.values+offset,*out=q+2*n*s.q();
            B *key=step ? out : k+first*s.k();
            B *value=step ? key+s.k() : v+first*s.k();
            if(step) out=value+s.k();
            if(live==n) {
                project(x,n,{{l.q,q,2*s.q()},{l.k,key,s.k()},{l.v,value,s.k()}},step!=nullptr,matrix);
            } else {
                linear(x,l.k,key,n,s.k(),s.hidden,matrix);
                linear(x,l.v,value,n,s.k(),s.hidden,matrix);
                if(live) linear(x+(n-live)*s.hidden,l.q,q,live,2*s.q(),s.hidden,matrix);
            }
            // The last block projects only live queries. Keys and values
            // still span the complete prefix. Save them before in-place RoPE.
            CAPTURE(15,q,live,2*s.q());
            CAPTURE(16,key,n,s.k());
            CAPTURE(17,value,n,s.k());
            rotate<<<n*s.kv,32>>>(key,l.kn,s.kv,s.dim,s.rope,first,s.theta,s.eps,s.dim,step,fused,graph_rounding);
            if(!live) return;
#ifdef MUXRT_HYBRID_CUBLAS
            // Choose the arithmetic from the original prefill window. Trimming
            // dead queries must not change the score or probability precision.
            int rows=n, end=first+n;
            // Short grants must use the same arithmetic as the full prompt.
            // Only plan with the full extent. KV reads stop at the live end.
            if(original>n) {
                rows=original;
                end=first-first%s.chunk+original;
            }
            const int grant=!step && gemm && gemm->supports_batch()
                ? attention_grant(rows,end,s.heads,s.context,score_limit,
                                  s.scratch(),size_t(rows)*3*(s.hidden+s.q())) : 0;
#endif
            first+=n-live;
            n=live;
            rotate<<<n*s.heads,32>>>(q,l.qn,s.heads,s.dim,s.rope,first,s.theta,s.eps,2*s.dim,step,fused,graph_rounding);
            if(step) append_kv<<<(s.k()+255)/256,256>>>(step,key,k,v,s.k());
            // Decode leaves the rest of the prompt arena idle. One row owns
            // three hidden buffers, gated Q, output, and the current K,V pair.
            // All widths are multiples of 16 so the next float is aligned.
            const size_t used=3*s.hidden+3*s.q()+2*s.k();
            if(step && used+2ull*s.heads*s.context<=s.scratch()) {
                float* scores=reinterpret_cast<float*>(scratch+used);
                scores_for<<<dim3((s.context+7)/8,s.heads),dim3(32,8)>>>(q,k,scores,s.heads,s.kv,s.dim,s.context,step);
                normalize_scores<<<s.heads,32>>>(scores,s.context,step);
                read_values<<<dim3((s.dim+31)/32,s.heads),dim3(32,8)>>>(q,v,scores,out,s.heads,s.kv,s.dim,s.context,step);
            #ifdef MUXRT_HYBRID_CUBLAS
            } else if(grant) {
                // These slots are private to this session and uncommitted.
                // Clear both tails so stale NaNs cannot enter the products.
                const int padded=(first+n+15)/16*16;
                if(padded>first+n) {
                    size_t bytes=size_t(padded-first-n)*s.k()*sizeof(B);
                    check(cudaMemsetAsync(k+(first+n)*s.k(),0,bytes));
                    check(cudaMemsetAsync(v+(first+n)*s.k(),0,bytes));
                }
                // Keep single-query prefill on the matrix reduction. A second
                // zero query uses the already budgeted full-window scratch.
                if(n==1) {
                    check(cudaMemsetAsync(q+2*s.q(),0,2*s.q()*sizeof(B)));
                    out=q+4*s.q();
                    batched_attention(*gemm,q,k,v,out,out+2*s.q(),s.heads,s.kv,s.dim,2,padded,first+2);
                } else {
                    const int slice=causal_slice_rows(grant,first,n,s.heads,s.dim,streaming);
                    attention_slices(*gemm,q,k,v,out,out+n*s.q(),s.heads,s.kv,s.dim,n,first,slice);
                }
            #endif
            } else if(n%8==0 && n/8*s.heads>=attention_blocks && 8*(first+n)*sizeof(float)<=score_limit) {
                attend_tile<8><<<n/8*s.heads,256,8*(first+n)*sizeof(float)>>>(q,k,v,out,s.heads,s.kv,s.dim,first,first+n,nullptr);
            } else {
                attend_tile<1><<<n*s.heads,256,(step ? s.context : first+n)*sizeof(float)>>>(q,k,v,out,s.heads,s.kv,s.dim,first,step ? s.context : first+n,step);
            }
            CAPTURE(8,out,n,s.q());
            linear(out,l.o,y,n,s.hidden,s.q(),matrix);
        }
    }

    std::vector<float> step_row(const llm::Row& row) {
        int n=row.cache.pending,first=row.cache.committed;
        require(row.cache.count==1 && row.cache.ids[0]<s.sessions && n>0 && n<=s.chunk &&
                first+n<=s.context,"invalid session range");
        const int total=n*s.hidden;
        // A short scheduling grant retains the original window's policy.
        const bool fragment=n<int(projection_rows) &&
            unsigned(first%s.chunk+n)<=row.prefill_window/projection_rows*projection_rows;
        B *x=scratch,*unit=x+total,*y=unit+total,*tmp=y+total,*gate=tmp,*up=gate+n*s.inner;
        TokenWindow tokens{};
        require(n<=std::size(tokens.ids),"token window exceeded");
        for(int i=0;i<n;++i) {
            require(unsigned(row.tokens[i])<s.vocab,"invalid input ID");
            tokens.ids[i]=row.tokens[i];
        }
#ifdef MUXRT_CAPTURE_OPERANDS
        operands.begin(first,n,row.need_logits,tokens.ids);
#endif
        muxrt::cuda::CapturedGraph* replay=nullptr;
#ifndef MUXRT_CAPTURE_OPERANDS
        if(first==0 && n>1 && row.need_logits && row.greedy_token &&
           size_t(n)*sizeof(int)<=size_t(s.vocab)*sizeof(B))
            replay=prefill.find_or_prepare({int(row.cache.ids[0]),n,row.greedy_logprob!=nullptr});
#endif
        auto launch=[&](const DecodeInput* step) {
            if(tied.codes) {
                if(step || replay) {
                    auto ids=step ? &step->token : reinterpret_cast<const int*>(logits);
                    gather_tied<<<n,256>>>(ids,tied,x,s.hidden);
                } else gather_tied<<<n,256>>>(tokens,tied,x,s.hidden);
            } else if(step) gather_one<<<1,256>>>(step,embedding,x,s.hidden);
            else if(replay) gather_ids<<<n,256>>>(reinterpret_cast<const int*>(logits),embedding,x,s.hidden);
            else gather<<<n,256>>>(tokens,embedding,x,s.hidden);
            // The down projection stays in y until the next normalization.
            // Only the last block may produce a partial set of rows.
            const B* pending=nullptr;
            for(auto& l:layers) {
                const bool mixer_matrix=l.mixer_matrix ? row.prefill_window>1 : fragment;
                const bool matrix=l.ffn_matrix ? row.prefill_window>1 : fragment;
                // Keep complete tiles on their original GEMM path. An
                // incomplete scalar FFN reduces each row independently.
                // Only the last output can reach the vocabulary projection.
                int live=n;
                if(&l==&layers.back()) {
                    live=row.need_logits ? (n-1)%projection_rows+1 : 0;
                    if(streaming && !matrix && live>1 && live<int(projection_rows)) live=1;
                }
                if(pending) residual_norm(x,pending,l.input,unit,s.hidden,s.eps,n);
                else normalize(x,l.input,unit,s.hidden,s.eps,n,row.prefill_window);
                CAPTURE(1,x,n,s.hidden);
                CAPTURE(2,unit,n,s.hidden);
                mix(l,unit,y,tmp,n,row.cache.ids[0],first,step,live,row.prefill_window,mixer_matrix);
                check(cudaGetLastError());
                if(!live) {
#ifdef MUXRT_CAPTURE_OPERANDS
                    operands.end();
#endif
                    return;
                }
                int count=live*s.hidden;
                CAPTURE(9,y,live,s.hidden);
                residual_norm(x+total-count,y,l.post,unit,s.hidden,s.eps,live);
                CAPTURE(10,unit,live,s.hidden);
                // Pack the same rows that share the projection schedule.
                B* activation=gate;
                const int elements=live*s.inner;
                const int tiled=matrix && live>=16 ? live : live/16*16;
                if(tiled && l.up==l.gate+size_t(s.inner)*s.hidden &&
                   3ull*total+3ull*elements<=s.scratch()) {
                    linear(unit,l.gate,gate,tiled,2*s.inner,s.hidden,matrix);
                    activation=gate+2*elements;
                    int bulk=tiled*s.inner;
                    packed_activation<<<(bulk+2047)/2048,256>>>(gate,activation,s.inner,bulk);
                    if(tiled<live) {
                        const B* suffix=unit+tiled*s.hidden;
                        B* tail=activation+bulk;
                        linear(suffix,l.gate,tail,live-tiled,s.inner,s.hidden,matrix);
                        linear(suffix,l.up,gate,live-tiled,s.inner,s.hidden,matrix);
                        combine<<<(elements-bulk+255)/256,256>>>(tail,gate,elements-bulk,true);
                    }
                } else {
                    project(unit,live,{{l.gate,gate,s.inner},{l.up,up,s.inner}},true,matrix);
                    combine<<<(elements+255)/256,256>>>(gate,up,elements,true);
                }
                CAPTURE(11,activation,live,s.inner);
                linear(activation,l.down,y,live,s.hidden,s.inner,matrix);
                CAPTURE(12,y,live,s.hidden);
                pending=y+(&l==&layers.back() ? count-s.hidden : 0);
                check(cudaGetLastError());
            }
            residual_norm(x+total-s.hidden,pending,scale,unit,s.hidden,s.eps,1);
            if(tied.codes)
                cached_row<true><<<s.vocab/4,dim3(32,4)>>>(tied.codes,nullptr,unit,logits,s.hidden);
            else linear(unit,embedding,logits,1,s.vocab,s.hidden);
            CAPTURE(13,unit,1,s.hidden);
            CAPTURE(14,logits,1,s.vocab);
#ifdef MUXRT_CAPTURE_OPERANDS
            operands.end();
#endif
            if(row.greedy_token) {
                check(cudaMemsetAsync(selection,0,sizeof(Pick)));
                muxrt::cuda::greedy::argmax<<<128,256>>>(logits,s.vocab,&selection->winner);
                if(row.greedy_logprob) {
                    muxrt::cuda::greedy::masses<<<256,256>>>(logits,s.vocab,selection,masses);
                    muxrt::cuda::greedy::logprob<<<1,256>>>(masses,selection);
                }
            }
        };
        Pick pick;
        size_t bytes=row.greedy_logprob ? sizeof(Pick) : sizeof(Choice);
        // A one-token prefill tail can have a different scan and attention
        // plan. Keep it out of the per-slot decode graph cache.
        if(n==1 && row.prefill_window<=1 && first>0 && row.need_logits && row.greedy_token) {
            DecodeInput current{tokens.ids[0],first};
#ifdef MUXRT_CAPTURE_OPERANDS
            // Synchronous diagnostic copies cannot run inside CUDA capture.
            // Keep the decode kernels and their one-row layout unchanged.
            if(operands.streaming()) {
                check(cudaMemcpy(input,&current,sizeof(current),cudaMemcpyHostToDevice));
                launch(input);
                check(cudaMemcpy(&pick,selection,bytes,cudaMemcpyDeviceToHost));
            } else
#endif
            decode[row.cache.ids[0]*2+(row.greedy_logprob!=nullptr)].run_to_host([&]{launch(input);},selection,&pick,bytes,
                                                {input,&current,sizeof(current)});
        } else if(replay) {
            // The three hidden buffers precede the shared mixer and FFN
            // temporaries. Prefer the latter when streaming weights evict them.
            auto hint=workspace.for_bytes(s.scratch()/s.chunk*n*sizeof(B),
                                          size_t(3)*s.hidden*n*sizeof(B));
            // The classifier writes logits only after the embedding lookup.
            replay->run_to_host([&]{launch(nullptr);},selection,&pick,bytes,
                                {logits,tokens.ids,size_t(n)*sizeof(int)},
                                hint ? &*hint : nullptr);
        } else {
            launch(nullptr);
            if(!row.need_logits) return {};
            if(row.greedy_token)
                check(cudaMemcpy(&pick,selection,bytes,cudaMemcpyDeviceToHost));
        }
        if(row.greedy_token) {
            *row.greedy_token=int(~unsigned(pick.winner));
#ifdef MUXRT_CAPTURE_RANKS
            // Copy only after CUDA graph replay and the normal greedy readback.
            ranks.record(logits,s.vocab,*row.greedy_token,unit,s.hidden);
#endif
            if(row.greedy_logprob) *row.greedy_logprob=pick.logprob;
            return {};
        }
        std::vector<B> host(s.vocab);
        check(cudaMemcpy(host.data(),logits,2*s.vocab,cudaMemcpyDeviceToHost));
        std::vector<float> result(s.vocab);
        for(int i=0;i<s.vocab;++i) result[i]=float(host[i]);
        return result;
    }
public:
    Decoder(ProgramMemory& pool,const Checkpoint& cp,const Json& plan)
        :Generation({unsigned(cp.shape.vocab),unsigned(cp.shape.context),unsigned(cp.shape.sessions),
                     unsigned(cp.shape.context),unsigned(cp.shape.chunk),unsigned(cp.shape.chunk*cp.shape.sessions),1,0,true,projection_rows,true}),
         s(cp.shape),decode(s.sessions*2) {
#ifdef MUXRT_CAPTURE_RANKS
        ranks.bind(cp.embedding);
#endif
        // Keep enough independent work to fill the device before sharing
        // inputs across lanes. Inspect once outside graph capture.
        muxrt_cuda_device_v1 hardware{};
        check(muxrt::cuda::inspect_device(hardware));
        streaming=hardware.major==12 && hardware.minor==0;
        muxrt::cuda::LaunchProfile tile;
        check(tile.inspect(attend_tile<8>,256,0,&hardware));
        attention_blocks=hardware.sms*tile.blocks_per_sm;
        scan_blocks=hardware.sms*2;
        // Allow at least three score tiles per SM and stay below the
        // per-block dynamic shared memory opt-in threshold.
        score_limit=std::min<size_t>(32768,hardware.shared_bytes_per_sm/3);
        input=static_cast<DecodeInput*>(pool.take(sizeof(DecodeInput),"decode input"));
        require(plan.at("context")==s.context && plan.at("max_sessions")==s.sessions &&
                plan.at("chunk")==s.chunk && plan.at("state_spec")==s.layout() &&
                !plan.contains("execution_plan"),"incompatible hybrid deployment");
        const auto& options=plan.at("options");
        graph_rounding=cp.graph_rounding;
        require(graph_rounding ? (options.contains("rounding") && options.at("rounding")=="graph") :
                !options.contains("rounding"),"rounding policy differs from imported deployment");
        require(cp.tails.empty() ? !options.contains("prefill_tails") :
                (options.contains("prefill_tails") && options.at("prefill_tails")==cp.tails),
                "prefill_tail policy differs from imported deployment");
        #ifdef MUXRT_HYBRID_CUBLAS
        if(s.chunk>=16 && muxrt::cuda::Bf16Gemm::supports_full_reduction())
            gemm.emplace().prepare(nullptr,true);
        #ifdef MUXRT_ALIGNED_PREFILL
        aligned_scan=chunk::aligned_device(hardware.major,hardware.minor,gemm.has_value());
        fused=!graph_rounding && aligned_scan && s.partial_rows()!=0 && s.key_heads==s.channels;
        #endif
        if(gemm && s.chunk>=128 && s.channels%16==0) parallel.prepare(hardware.ordinal);
        #ifdef MUXRT_HYBRID_LT
        if(gemm) plans.emplace();
        #endif
        #endif
        selection=static_cast<Pick*>(pool.take(sizeof(Pick),"greedy token"));
        masses=static_cast<float*>(pool.take(256*sizeof(float),"logprob partials"));
        std::vector<char> buffer(4<<20);
        auto copy=[&](const Tensor& t,char* dst) {
            std::ifstream in(t.file,std::ios::binary);
            in.seekg(t.offset);
            for(size_t i=0;i<t.bytes;i+=buffer.size()) {
                auto bytes=std::min(t.bytes-i,buffer.size());
                require(bool(in.read(buffer.data(),bytes)),"short checkpoint read");
                check(cudaMemcpy(dst+i,buffer.data(),bytes,cudaMemcpyHostToDevice));
            }
            return static_cast<const void*>(dst);
        };
        auto load=[&](const Tensor& t) {
            return copy(t,static_cast<char*>(pool.take(t.bytes,"checkpoint tensor")));
        };
        // Give sibling matrices one allocation. Their individual views are
        // still valid for multi-row GEMM and no second weight copy is needed.
        struct Part { const Tensor& tensor; const B*& view; };
        auto pack=[&](std::initializer_list<Part> parts) {
            size_t bytes=0;
            for(auto part:parts) bytes+=part.tensor.bytes;
            auto dst=static_cast<char*>(pool.take(bytes,"projection group"));
            for(auto part:parts) {
                part.view=static_cast<const B*>(copy(part.tensor,dst));
                dst+=part.tensor.bytes;
            }
        };
        auto weight=[&](const Tensor& t) {return static_cast<const B*>(load(t));};
        const size_t table_bytes=streaming ? TiedRows::sm120_bytes(cp) : cp.embedding.bytes;
        auto table=static_cast<char*>(pool.take(table_bytes,"tied embedding"));
        scale=weight(cp.norm);
        for(const auto& src:cp.layers) {
            bool recurrent=s.recurrent[layers.size()];
            Block l{};
#ifdef MUXRT_MATRIX_TAILS
            l.mixer_matrix=l.ffn_matrix=true;
#endif
            if(!cp.tails.empty()) {
                const auto& mode=cp.tails[layers.size()];
                l.mixer_matrix=mode=="matrix" || mode=="mixer-matrix";
                l.ffn_matrix=mode=="matrix" || mode=="ffn-matrix";
            }
            l.input=weight(src.input); l.post=weight(src.post); pack({{src.gate,l.gate},{src.up,l.up}}); l.down=weight(src.down);
            if(recurrent) {
                pack({{src.qkv,l.qkv},{src.z,l.z},{src.a,l.a},{src.b,l.b}}); l.o=weight(src.o);
                l.conv=weight(src.conv); l.bias=weight(src.bias);
                l.log_rate=static_cast<const float*>(load(src.log_rate));
                l.scale=static_cast<const float*>(load(src.scale));
                l.history=static_cast<B*>(pool.take(2*s.sessions*s.history(),"channel history"));
                l.state=static_cast<float*>(pool.take(4*s.sessions*s.state(),"matrix state"));
                if(s.partial_rows()) l.partial=static_cast<B*>(pool.take(s.sessions*s.partial_bytes(),"partial tile"));
            } else {
                pack({{src.q,l.q},{src.k,l.k},{src.v,l.v}}); l.o=weight(src.o); l.qn=weight(src.qn); l.kn=weight(src.kn);
                size_t bytes=size_t(2)*s.sessions*s.context*s.k();
                l.keys=static_cast<B*>(pool.take(bytes,"keys"));
                l.values=static_cast<B*>(pool.take(bytes,"values"));
            }
            layers.push_back(l);
        }
        projections.load(pool,cp,plan.at("options"),layers,streaming);
        prepared=static_cast<float4*>(pool.take(sizeof(float4)*s.chunk*s.channels,"scan controls"));
        scratch=static_cast<B*>(pool.take(2*s.scratch(),"token scratch"));
        if(streaming) workspace.prepare(hardware.ordinal,scratch,s.scratch()*sizeof(B));
        logits=static_cast<B*>(pool.take(2*s.vocab,"logits"));
        // During load the token scratch and score workspace are idle.
        embedding=nullptr;
        if(table_bytes<cp.embedding.bytes) {
            require(tied.load(cp.embedding,reinterpret_cast<unsigned*>(table),table_bytes,
                              scratch,s.scratch(),reinterpret_cast<unsigned*>(masses),buffer,check),
                    "tied embedding exceeded inspected storage");
        } else embedding=static_cast<const B*>(copy(cp.embedding,table));
    }
    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows,double) override {
        std::vector<std::vector<float>> result;
        try {
            for(auto& row:rows) result.push_back(step_row(row));
            check(cudaStreamSynchronize(cudaStreamPerThread));
        } catch(...) {
            cudaStreamSynchronize(cudaStreamPerThread);
            throw;
        }
        return result;
    }
};
}

int main(int argc,char** argv) try {
    using namespace hybrid;
    if(argc==4 && std::string(argv[1])=="--inspect") {
        Checkpoint cp(argv[2],read(argv[3]));
        auto result=cp.describe();
        ProjectionViews(cp).advertise(result["target"],cp.embedding.bytes-TiedRows::sm120_bytes(cp));
        std::cout<<result.dump()<<"\n";
        return 0;
    }
    require(argc==1,"expected --inspect MODEL DESCRIPTOR");
    check(cudaSetDeviceFlags(cudaDeviceScheduleYield));
    CudaFixedPool pool(CudaFixedPool::Lifetime::LoadOnly);
    return serve_model([&](const fs::path& root,const Json& plan) {
        Checkpoint cp(root,read(root/"plugin.json"));
        // The package advertises a ceiling. Allocate only the slots bound
        // by this deployment, including replay graphs and recurrent state.
        cp.shape.sessions=extent(plan.at("max_sessions"),cp.shape.sessions);
        return std::make_unique<Decoder>(pool,cp,plan);
    },&pool);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
