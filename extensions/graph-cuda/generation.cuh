// Graph-level token feedback. The cursor owns the sampled ID pages and
// publishes them in the same transaction as attention and recurrent state.
#pragma once
namespace graph {

// Incremental continuations own only the current prompt segment. Positions
// in attention history, feedback and client receipts remain absolute.
static uint64_t prompt_size(const Json& request) {
    return request.value("_prompt_begin",uint64_t(0))+request.at("token_ids").size();
}

static uint64_t turn_rows(const Json& request,uint64_t pos,uint32_t limit,uint32_t coalesce_rows) {
    if (!limit) return 1;
    auto prompt=prompt_size(request);
    if (pos>=prompt) return 1;
    if (request.contains("prefill_rows")) {
        const auto& value=request.at("prefill_rows");
        require(value.is_number_integer() && value>0 && value<=limit,"invalid request prefill_rows");
        limit=value.get<uint32_t>();
    }
    // The planner may allow a short continuation to cross a logical page
    // edge when every writer has one contiguous reservation. Never exceed
    // the request block limit or change the alignment of a longer run.
    auto offset=pos%Prefix::page_rows;
    if (offset && prompt-pos>std::min(limit,coalesce_rows))
        limit=std::min<uint32_t>(limit,Prefix::page_rows-offset);
    return std::min<uint64_t>(prompt-pos,limit);
}

static bool prompt_only(const Json& request,uint64_t end) {
    auto size=prompt_size(request);
    return end<size || (end==size && request.value("more_prompt",false));
}

// Keep the feedback page initialized even when the prompt supplies the next ID.
__global__ void clear_feedback(int* output,unsigned count) {
    for (unsigned i=threadIdx.x;i<count;i+=blockDim.x) output[i]=0;
}

static uint64_t token_steps(const Json& request, uint64_t capacity, bool greedy) {
    const auto& tokens=request.at("token_ids");
    const auto begin=request.value("_prompt_begin",uint64_t(0));
    require(tokens.is_array() && begin<=capacity && tokens.size()<=capacity-begin &&
            (begin || !tokens.empty()),"invalid token count");
    const auto prompt_rows=begin+tokens.size();
    bool prompt=request.value("more_prompt",false);
    bool extend=request.value("more_generation",false);
    require(!(prompt && extend),"ambiguous token boundary");
    if (!greedy) {
        require(!prompt && !extend,"generation plan required");
        require(!request.contains("max_new_tokens"),"generation plan required");
        return prompt_rows;
    }
    const auto& n=request.at("max_new_tokens");
    require(n.is_number_integer() && n>0 && n<=capacity-prompt_rows+1,"invalid generation length");
    auto steps=prompt_rows+n.get<uint64_t>()-1;
    require(!(prompt || extend) || steps<capacity,"no capacity for continuation");
    return steps;
}

// At a prompt boundary the next row is still teacher-forced. At a generation
// boundary the next embedding must consume the previous greedy sample.
static Json resume_tokens(const Json& input,uint64_t position,const Json& chunk,
                          uint64_t capacity,uint64_t vocab,bool incremental) {
    const auto& data=chunk.at("data");
    require(data.is_object() && data.size()==1,"expected a single continuation field");
    bool more=!chunk.value("end",false);
    // Stage metadata and the new segment privately. A failed continuation
    // leaves the previous cursor intact. Replay needs the full input again.
    Json updated;
    if (incremental) {
        updated=Json::object();
        for (auto it=input.begin();it!=input.end();++it)
            if (it.key()!="token_ids") updated[it.key()]=it.value();
        updated["_prompt_begin"]=prompt_size(input);
        updated["token_ids"]=Json::array();
    } else updated=input;
    if (input.value("more_prompt",false)) {
        const auto& ids=data.at("token_ids");
        require(position==prompt_size(input) && ids.is_array() &&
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
        // Only a successfully accepted continuation can advance the output cursor.
        // Position is exclusive in the prediction history, including prompt rows.
        if (input.value("stream_delta",false)) updated["_prediction_begin"]=position;
        updated["more_generation"]=more;
    }
    token_steps(updated,capacity,true);
    return updated;
}

__global__ void feedback(TokenRows<int> rows, unsigned start,
                         const B* table, B* output, int features, int elements, bool packed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    unsigned pos=start+i/features;
    // An invalid prediction stays in the history for the command fence.
    // Never index outside the table while that check is outstanding.
    int id=max(0,*rows.row(pos,1));
    output[i]=panels::lookup(table,id,i%features,features,packed);
}

// Prompt IDs are immutable launch arguments, independent of KV page layout.
// Keep short packets small and pass a full prefill block without a device copy.
template<int Width> struct PromptIds { unsigned ids[Width]; };
static_assert(sizeof(PromptIds<Prefix::max_prefill>) <= 2048);

template<int Width>
__global__ void gather_prompt(const __grid_constant__ PromptIds<Width> prompt,const B* table,
                              B* out,unsigned features,unsigned n,bool packed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=panels::lookup(table,prompt.ids[i/features],i%features,features,packed);
}

static void embedding(const TensorModel::Frame& frame, const Operand& table, B* output,
                      int capacity, int first, int end, bool greedy) {
    if (frame.position==0) {
        require(!frame.request.contains("_prompt_begin"),"reserved prompt cursor");
        require(!frame.request.contains("_prediction_begin"),"reserved prediction cursor");
        if (frame.request.contains("stop_ids")) {
            const auto& stops=frame.request.at("stop_ids");
            require(greedy && stops.is_array(),"stop_ids requires an array and a generation plan");
            for (const auto& id:stops)
                require(id.is_number_integer() && id>=0 && id<table.shape[0],"stop ID out of vocabulary");
        }
        if (frame.request.contains("stream_delta"))
            require(greedy && frame.request.at("stream_delta").is_boolean(),
                    "stream_delta requires a boolean and a generation plan");
    }
    auto steps=token_steps(frame.request,capacity,greedy);
    require(steps>=unsigned(end),"short token input");
    const auto& ids=frame.request.at("token_ids");
    const auto begin=frame.request.value("_prompt_begin",uint64_t(0));
    require(unsigned(first)>=begin,"prompt segment precedes cursor");
    unsigned features=table.shape[1];
    int i=first;
    auto submit=[&](auto prompt,int count) {
        for (int j=0;j<count;++j) {
            const auto& id=ids.at(i+j-begin);
            require(id.is_number_integer() && id>=0 && id<table.shape[0],"token out of vocabulary");
            prompt.ids[j]=id.get<unsigned>();
        }
        unsigned n=count*features;
        gather_prompt<<<(n+255)/256,256>>>(prompt,table.weight,output+(i-first)*features,features,n,table.packed);
        check(cudaGetLastError());
        i+=count;
    };
    const int prompt_end=std::min(end,int(begin+ids.size()));
    while (i<prompt_end) {
        int count=std::min(int(Prefix::max_prefill),prompt_end-i);
        if (count<=16) submit(PromptIds<16>{},count);
        else submit(PromptIds<Prefix::max_prefill>{},count);
    }
    if (i==end) return;
    auto rows=TokenRows<int>::paged(frame.state(frame.state_count()-1).value(),frame.position);
    // Prediction at position p supplies input p+1. No CPU token round trip.
    int elements=(end-i)*features;
    feedback<<<(elements+255)/256,256>>>(rows,i-1,table.weight,output+(i-first)*features,features,elements,table.packed);
    check(cudaGetLastError());
}

namespace selection=muxrt::cuda::greedy;
constexpr unsigned scan_blocks=128, scan_threads=128;
constexpr unsigned partials=scan_blocks*scan_threads/32;
constexpr unsigned scan_bytes=partials*sizeof(selection::Choice);
constexpr unsigned split_vocab=32768;

__global__ void argmax_token(const B* logits, int n, int* output, unsigned unused,
                             const selection::Choice* partial=nullptr) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    selection::Choice best=0;
    if (partial) best=partial[threadIdx.x];
    else {
        logits+=blockIdx.x*n;
        for (int i=threadIdx.x;i<n;i+=blockDim.x) {
            auto candidate=selection::rank<true>(float(logits[i]),i);
            if (candidate>best) best=candidate;
        }
    }
    best=selection::warp_best(best);
    if (blockDim.x>32) {
        __shared__ selection::Choice values[32];
        if (!lane) values[warp]=best;
        __syncthreads();
        if (warp) return;
        best=selection::warp_best(lane<blockDim.x/32 ? values[lane] : 0);
    }
    // Feedback is indexed by absolute position. Earlier prompt slots
    // are never sampled or returned, and must not retain old arena data.
    for (unsigned i=lane;i<unused;i+=32) output[i]=0;
    if (!lane) output[unused+blockIdx.x]=best==~selection::Choice(0) ? -1 : int(~unsigned(best));
}

static Decision finish_tokens(const Json& input, const string& phase, uint64_t pos,
                              uint64_t capacity, const Tensor& sample,GraphFence* fence,
                              bool narrow,bool skip,bool replay) {
    auto steps=token_steps(input,capacity,true);
    auto count=sample.spec().elements();
    auto end=pos+count;
    require(count<=Prefix::max_prefill && end<=steps,"invalid token block");
    auto prompt=prompt_size(input);
    const bool wait=input.value("more_prompt",false) && end==prompt;
    string next=phase=="prefill" && end>=prompt ? "decode" : phase;
    // In a narrowed block only the last slot contains an actual prediction.
    // The other slots are initialized to zero by argmax_token. The last
    // prompt prediction is also the first decode input, so a direct command
    // can validate it together with the rest of the generated range.
    // A replay can prepare the next graph while this single generated
    // row completes. Prompt blocks and client boundaries stay synchronous.
    auto stops=input.find("stop_ids");
    const bool check_stop=stops!=input.end() && !stops->empty() && !wait && end>=prompt;
    if (replay && fence && fence->streaming() && check_stop && pos>=prompt && count==1 && end<steps) {
        auto begin=input.value("_prediction_begin",uint64_t(prompt-1));
        require(begin>=prompt-1 && begin<end,"invalid prediction cursor");
        fence->defer_stop(sample,begin,end,*stops);
        return {next,nullptr,count,"tokens"};
    }
    if (fence && !check_stop && !wait && end>=prompt && end<steps && (narrow || count==1)
            && fence->defer(sample,end-1))
        return {next,nullptr,count,"tokens"};

    bool stopped=false;
    std::vector<int> ids;
    if (wait || end<steps || (!narrow && count>1)) {
        if (skip && (wait || end<prompt)) {
            // clear_feedback produced no predictions. Drain before exposing
            // the input boundary, or at the end of this direct command.
            GraphFence::intermediate(fence);
        } else {
            const auto n=narrow ? 1 : count;
            int latest[Prefix::max_prefill];
            auto* src=static_cast<const int*>(sample.data())+(count-n);
            check(cudaMemcpy(latest,src,n*sizeof(int),cudaMemcpyDeviceToHost));
            for (uint64_t i=0;i<n;++i) require(latest[i]>=0,"nonfinite generation logits");
            // Only the last prompt row predicts a generated ID. Ignore
            // teacher-forced rows, including any temporary prompt boundary.
            if (check_stop)
                stopped=std::find(stops->begin(),stops->end(),latest[n-1])!=stops->end();
            if (!wait && end==prompt && (end==steps || stopped)) ids.push_back(latest[n-1]);
        }
        if (wait) return {phase,nullptr,count,"tokens",{{"accepted_tokens",end}}};
        if (end<steps && !stopped) return {next,nullptr,count,"tokens"};
    }
    auto begin=input.value("_prediction_begin",uint64_t(prompt-1));
    require(begin>=prompt-1 && begin<end,"invalid prediction cursor");
    if (ids.empty()) ids=read_predictions(sample,begin,end);
    else require(begin==end-1,"invalid terminal prediction block");
    if (fence) fence->covered();
    if (check_stop && !stopped)
        stopped=std::find(stops->begin(),stops->end(),ids.back())!=stops->end();
    if (!stopped && input.value("more_generation",false))
        return {next,nullptr,count,"tokens",{{"token_ids",ids},{"position",steps}}};
    return {"",Json{{"token_ids",ids}},count,"tokens"};
}
} // namespace graph
