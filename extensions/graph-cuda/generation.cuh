// Graph-level token feedback. The cursor owns the sampled ID pages and
// publishes them in the same transaction as attention and recurrent state.
#pragma once
namespace graph {

static uint64_t turn_rows(const Json& request,uint64_t pos,uint32_t limit) {
    if (!limit) return 1;
    auto prompt=request.at("token_ids").size();
    if (pos>=prompt) return 1;
    if (request.contains("prefill_rows")) {
        const auto& value=request.at("prefill_rows");
        require(value.is_number_integer() && value>0 && value<=limit,"invalid request prefill_rows");
        limit=value.get<uint32_t>();
    }
    // A previous chunk may have stopped inside a page. Complete its
    // tail first, then reserve a contiguous run on the next turn.
    auto offset=pos%Prefix::page_rows;
    if (offset) limit=std::min<uint32_t>(limit,Prefix::page_rows-offset);
    return std::min<uint64_t>(prompt-pos,limit);
}

static uint64_t token_steps(const Json& request, uint64_t capacity, bool greedy) {
    const auto& tokens=request.at("token_ids");
    require(tokens.is_array() && !tokens.empty() && tokens.size()<=capacity,"invalid token count");
    bool prompt=request.value("more_prompt",false);
    bool extend=request.value("more_generation",false);
    require(!(prompt && extend),"ambiguous token boundary");
    if (!greedy) {
        require(!prompt && !extend,"generation plan required");
        require(!request.contains("max_new_tokens"),"generation plan required");
        return tokens.size();
    }
    const auto& n=request.at("max_new_tokens");
    require(n.is_number_integer() && n>0 && n<=capacity-tokens.size()+1,"invalid generation length");
    auto steps=tokens.size()+n.get<uint64_t>()-1;
    require(!(prompt || extend) || steps<capacity,"no capacity for continuation");
    return steps;
}

// At a prompt boundary the next row is still teacher-forced. At a generation
// boundary the next embedding must consume the previous greedy sample.
static Json resume_tokens(const Json& input,uint64_t position,const Json& chunk,
                          uint64_t capacity,uint64_t vocab) {
    const auto& data=chunk.at("data");
    require(data.is_object() && data.size()==1,"expected a single continuation field");
    bool more=!chunk.value("end",false);
    Json updated=input;
    if (input.value("more_prompt",false)) {
        const auto& ids=data.at("token_ids");
        require(position==input.at("token_ids").size() && ids.is_array() &&
                !ids.empty() && ids.size()<=capacity-position,"invalid prompt continuation");
        auto& tokens=updated.at("token_ids");
        for (const auto& id:ids) {
            require(id.is_number_integer() && id>=0 && id<vocab,"token out of vocabulary");
            tokens.push_back(id);
        }
        updated["more_prompt"]=more;
    } else {
        const auto& extra=data.at("max_new_tokens");
        require(input.value("more_generation",false) && position==token_steps(input,capacity,true) &&
                extra.is_number_integer() && extra>0 && extra<=capacity-position,
                "invalid generation continuation");
        updated["max_new_tokens"]=input.at("max_new_tokens").get<uint64_t>()+extra.get<uint64_t>();
        updated["more_generation"]=more;
    }
    token_steps(updated,capacity,true);
    return updated;
}

__global__ void feedback(const int* const* pages, unsigned width, unsigned start,
                         const B* table, B* output, int features, int elements, bool packed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    unsigned pos=start+i/features;
    int id=pages[pos/width][pos%width];
    output[i]=panels::lookup(table,id,i%features,features,packed);
}

struct PromptIds { unsigned ids[Prefix::page_rows]; };
__global__ void gather_prompt(PromptIds prompt,const B* table,B* out,unsigned features,unsigned n,bool packed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=panels::lookup(table,prompt.ids[i/features],i%features,features,packed);
}

static void embedding(const TensorModel::Frame& frame, const Operand& table, B* output,
                      int capacity, int first, int end, bool greedy) {
    auto steps=token_steps(frame.request,capacity,greedy);
    require(steps>=unsigned(end),"short token input");
    const auto& ids=frame.request.at("token_ids");
    unsigned features=table.shape[1];
    int i=first;
    while (i<end && i<int(ids.size())) {
        PromptIds prompt{};
        int count=std::min({int(Prefix::page_rows),end-i,int(ids.size())-i});
        for (int j=0;j<count;++j) {
            const auto& id=ids.at(i+j);
            require(id.is_number_integer() && id>=0 && id<table.shape[0],"token out of vocabulary");
            prompt.ids[j]=id.get<unsigned>();
        }
        unsigned n=count*features;
        gather_prompt<<<(n+255)/256,256>>>(prompt,table.weight,output+(i-first)*features,features,n,table.packed);
        check(cudaGetLastError());
        i+=count;
    }
    if (i==end) return;
    const auto* rows=frame.state(frame.state_count()-1).value().history();
    require(rows && rows->size()==frame.position,"missing token feedback");
    // Prediction at position p supplies input p+1. No CPU token round trip.
    int elements=(end-i)*features;
    feedback<<<(elements+255)/256,256>>>(static_cast<const int* const*>(rows->directory()),
        rows->width(),i-1,table.weight,output+(i-first)*features,features,elements,table.packed);
    check(cudaGetLastError());
}

__device__ inline void warp_argmax(float& best,int& token) {
    for (int d=16;d;d/=2) {
        float other=__shfl_xor_sync(0xffffffff,best,d);
        int id=__shfl_xor_sync(0xffffffff,token,d);
        if (other>best || (other==best && id<token)) { best=other; token=id; }
    }
}

__global__ void argmax_token(const B* logits, int n, int* output, unsigned unused) {
    logits+=blockIdx.x*n;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float best=-INFINITY;
    int token=n;
    bool invalid=false;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) {
        float v=float(logits[i]);
        invalid|=!isfinite(v);
        if (v>best) { best=v; token=i; }
    }
    warp_argmax(best,token);
    int bad=__any_sync(0xffffffff,invalid);
    if (blockDim.x>32) {
        __shared__ float values[32];
        __shared__ int indices[32];
        if (!lane) {
            values[warp]=best;
            indices[warp]=bad ? -1 : token;
        }
        __syncthreads();
        if (warp) return;
        best=lane<blockDim.x/32 ? values[lane] : -INFINITY;
        token=lane<blockDim.x/32 ? indices[lane] : n;
        bad=__any_sync(0xffffffff,token<0);
        warp_argmax(best,token);
    }
    // Feedback is indexed by absolute position. Earlier prompt slots
    // are never sampled or returned, and must not retain old arena data.
    for (unsigned i=lane;i<unused;i+=32) output[i]=0;
    if (!lane) output[unused+blockIdx.x]=bad ? -1 : token;
}

static Decision finish_tokens(const Json& input, const string& phase, uint64_t pos,
                              uint64_t capacity, const Tensor& sample) {
    auto steps=token_steps(input,capacity,true);
    int latest[Prefix::max_prefill];
    auto count=sample.spec().elements();
    auto end=pos+count;
    require(count<=Prefix::max_prefill && end<=steps,"invalid token block");
    check(cudaMemcpy(latest,sample.data(),count*sizeof(int),cudaMemcpyDeviceToHost));
    for (uint64_t i=0;i<count;++i) require(latest[i]>=0,"nonfinite generation logits");
    auto prompt=input.at("token_ids").size();
    if (input.value("more_prompt",false) && end==prompt)
        return {phase,nullptr,count,"tokens",{{"accepted_tokens",end}}};
    string next=phase=="prefill" && end>=prompt ? "decode" : phase;
    if (end<steps) return {next,nullptr,count,"tokens"};
    auto* rows=sample.history();
    require(rows && rows->size()==steps,"incomplete token history");
    auto begin=input.at("token_ids").size()-1;
    std::vector<int> ids(steps-begin);
    for (auto i=begin;i<steps;) {
        auto offset=i%rows->width();
        auto n=std::min<uint64_t>(rows->width()-offset,steps-i);
        auto* data=static_cast<const int*>(rows->page(i/rows->width()))+offset;
        check(cudaMemcpy(ids.data()+(i-begin),data,n*sizeof(int),cudaMemcpyDeviceToHost));
        i+=n;
    }
    if (input.value("more_generation",false))
        return {next,nullptr,count,"tokens",{{"token_ids",ids},{"position",steps}}};
    return {"",Json{{"token_ids",ids}},count,"tokens"};
}
} // namespace graph
