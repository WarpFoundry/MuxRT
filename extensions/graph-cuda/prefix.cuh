// Validate the producer's row-dependency proof before admitting any state.
// Equal extents alone do not imply equal semantics (T may equal head width).
#pragma once
namespace graph {

static bool causal_op(const Json& name) {
    return name=="causal_gqa" || name=="causal_sdpa";
}

struct Prefix {
    static constexpr uint32_t page_rows=16, max_prefill=512;
    bool host_weights=false;
    bool greedy=false, contiguous=false;
    uint32_t prefill=0, coalesce_rows=0;
    string phase = "forward";
    std::vector<string> axes;
    std::set<string> history;
    std::map<string,string> views;
    // One immutable allocation per weight and one Prefix per lowering.
    std::map<const B*,uint32_t> proven_masks;
    std::map<string,uint32_t> filter_spans;
    std::map<string,uint32_t> windows, bias_spans, rings, scores;
    Json states = Json::object(), groups = Json::array();

    explicit Prefix(const Json& graph) {
        greedy=graph.contains("generation");
        if (greedy) require(graph.at("generation")=="greedy" && graph.contains("prefix") &&
                            graph.at("prefix").value("page_rows",0)==page_rows,"invalid generation plan");
        if (!graph.contains("prefix")) return;
        const auto& proof = graph.at("prefix");
        if (proof.contains("contiguous_history")) {
            require(greedy && proof.at("fallback").is_null() && proof.at("contiguous_history")==true,
                    "invalid contiguous history plan");
            contiguous=true;
        }
        if (proof.contains("prefill_rows")) {
            const auto& limit=proof.at("prefill_rows");
            require(greedy && proof.at("fallback").is_null() && limit.is_number_integer() &&
                    limit>0 && limit<=max_prefill && limit<=graph.at("nodes").front().at("shape").at(0),
                    "invalid prefill_rows for generation plan");
            prefill=limit.get<uint32_t>();
        }
        if (proof.contains("coalesce_rows")) {
            const auto& bound=proof.at("coalesce_rows");
            require(contiguous && !proof.contains("history_windows") && bound.is_number_unsigned() &&
                    bound>=2 && bound<=prefill,"invalid prompt coalescing limit");
            coalesce_rows=bound.get<uint32_t>();
        }
        axes = proof.at("axes").get<std::vector<string>>();
        const auto& nodes = graph.at("nodes");
        require(axes.size()==nodes.size() && axes.back()=="rows","invalid sequence axes");
        if (!proof.at("fallback").is_null()) {
            require(proof.at("fallback").is_string(),"invalid fallback reason");
            require(!proof.contains("score_windows") && !proof.contains("history_windows") && !proof.contains("history_pages"),"replay cannot trim history");
            require(!proof.contains("key_views"),"replay cannot alias key pages");
            phase = "replay";
            return;
        }
        require(proof.value("page_rows",0)==page_rows,"regenerate prefix package with paged rows");
        phase = "append";
        if (proof.contains("key_views")) {
            const auto& declared=proof.at("key_views");
            require(declared.is_object() && !declared.empty(),"invalid key views");
            for (size_t i=0;i<nodes.size();++i) {
                auto id="n"+std::to_string(i);
                if (!declared.contains(id)) continue;
                auto src=declared.at(id).get<string>();
                require(axes[i]=="keys" && nodes[i].at("op")=="transpose" &&
                        nodes[i].at("args")==Json::array({src}),"invalid key view source");
                views.emplace(id,src);
            }
            require(views.size()==declared.size(),"unknown key view");
        }
        auto bounds=[&](const char* field,auto& dest,const char* error) {
            if (!proof.contains(field)) return;
            const auto& entries=proof.at(field);
            require(entries.is_object() && !entries.empty(),error);
            for (auto it=entries.begin();it!=entries.end();++it) {
                require(it.value().is_number_unsigned() && it.value()>0 &&
                        it.value()<nodes.front().at("shape").at(0),error);
                dest.emplace(it.key(),it.value().get<uint32_t>());
            }
        };
        bounds("history_windows",windows,"invalid history window");
        bounds("score_windows",scores,"invalid score window");
        if (proof.contains("history_pages")) {
            const auto& pages=proof.at("history_pages");
            require(pages.is_object() && !pages.empty(),"invalid history pages");
            for (auto it=pages.begin();it!=pages.end();++it) {
                require(windows.count(it.key()) && it.value().is_number_unsigned() &&
                        it.value()>0 && it.value()<=UINT32_MAX,"invalid history page claim");
                rings.emplace(it.key(),it.value().get<uint32_t>());
            }
        }
        if (!greedy) history.insert("n"+std::to_string(nodes.size()-1));
        for (size_t i=0; i<nodes.size(); ++i) {
            if (axes[i]=="keys") {
                auto id="n"+std::to_string(i);
                history.insert(views.count(id) ? views.at(id) : id);
            }
            const auto& n=nodes.at(i);
            if (n.at("op")=="causal_filter") history.insert(n.at("args").at(0).get<string>());
            if (causal_op(n.at("op"))) {
                history.insert(n.at("args").at(1).get<string>());
                history.insert(n.at("args").at(2).get<string>());
            }
            if (n.at("op")=="matmul" && axes[i]=="rows") {
                auto rhs=n.at("args").at(1).get<string>();
                if (!graph.at("constants").contains(rhs)) history.insert(rhs);
            }
        }
    }

    // Check every history edge against the actual mask, including shared
    // keys, independent value readers and unrestricted GQA consumers.
    void verify_windows(const Json& nodes) const {
        if (windows.empty() && scores.empty()) return;
        std::map<string,size_t> ids;
        std::set<string> checked,checked_scores;
        auto check=[&](const string& state,uint32_t span) {
            auto it=windows.find(state);
            if (it==windows.end()) return;
            require(it->second>=span,"history window hides a visible key or value");
            checked.insert(state);
        };
        for (size_t i=0;i<nodes.size();++i) {
            const auto& node=nodes.at(i);
            const auto& args=node.at("args");
            auto id="n"+std::to_string(i);
            ids.emplace(id,i);
            if (node.at("op")=="causal_filter")
                check(args.at(0).get<string>(),filter_spans.at(id));
            if (causal_op(node.at("op"))) {
                require(!windows.count(args.at(1).get<string>()) && !windows.count(args.at(2).get<string>()),
                        "unbounded attention history");
            } else if (axes[i]=="bias") {
                auto score=args.at(0).get<string>();
                if (!ids.count(score)) score=args.at(1).get<string>();
                if (auto it=scores.find(score);it!=scores.end()) {
                    require(it->second>=bias_spans.at(id),"score window hides a visible key");
                    checked_scores.insert(score);
                }
                auto key=nodes.at(ids.at(score)).at("args").at(1).get<string>();
                check(views.count(key) ? views.at(key) : key,bias_spans.at(id));
            } else if (node.at("op")=="matmul" && axes[i]=="rows") {
                auto value=args.at(1).get<string>();
                if (!windows.count(value)) continue;
                const auto& softmax=nodes.at(ids.at(args.at(0).get<string>()));
                check(value,bias_spans.at(softmax.at("args").at(0).get<string>()));
            }
        }
        require(checked_scores.size()==scores.size(),"unknown or unused score window");
        require(checked.size()==windows.size(),"unknown or unused history window");
    }

    uint32_t verify_mask(const Operand& operand) {
        const size_t width=operand.shape[0];
        require(operand.weight && width==operand.shape[1],"expected square mask");
        if (auto it=proven_masks.find(operand.weight);it!=proven_masks.end()) return it->second;
        uint32_t span=0;
        // Verify bounded strips, avoiding one synchronous device copy per row.
        const size_t rows=std::min(width,std::max<size_t>(1,(256u<<10)/(width*sizeof(uint16_t))));
        std::vector<uint16_t> strip(rows*width);
        for (size_t start=0; start<width; start+=rows) {
            const auto count=std::min(rows,width-start);
            const auto bytes=count*width*sizeof(uint16_t);
            const auto* data=operand.weight+start*width;
            if (host_weights) std::memcpy(strip.data(),data,bytes);
            else check(cudaMemcpy(strip.data(),data,bytes,cudaMemcpyDeviceToHost));
            for (size_t i=0; i<count; ++i) {
                const auto* row=strip.data()+i*width;
                bool visible=false;
                for (size_t j=0; j<width; ++j) {
                    if (row[j]==0xff80) continue;
                    require(j<=start+i && (row[j]&0x7f80)!=0x7f80,"unproven causal mask");
                    if (!visible) span=std::max(span,uint32_t(start+i+1-j));
                    visible=true;
                }
                require(visible,"unproven causal mask: empty attention row");
            }
        }
        proven_masks.emplace(operand.weight,span);
        return span;
    }

    Axis verify(size_t i, Op op, const std::vector<Operand>& args) {
        if (phase=="forward") return Axis::full;
        auto a=args.empty() ? Axis::full : args[0].axis;
        auto b=args.size()<2 ? Axis::full : args[1].axis;
        const auto& declared=axes.at(i);
        switch (op) {
        case Op::embedding:
        case Op::input:
            if (declared=="rows") return Axis::rows;
            break;
        case Op::delta:
            if (declared=="rows" && std::all_of(args.begin(),args.end(),
                    [](const Operand& x){return x.axis==Axis::rows;})) return Axis::rows;
            break;
        case Op::causal_filter:
            if (a==Axis::rows && b==Axis::weight && declared=="rows") {
                filter_spans.emplace("n"+std::to_string(i),args[1].shape[0]);
                return Axis::rows;
            }
            break;
        case Op::gqa:
            if (a==Axis::rows && b==Axis::rows && args[2].axis==Axis::rows && declared=="rows")
                return Axis::rows;
            break;
        case Op::linear:
        case Op::norm:
        case Op::rotary:
        case Op::silu:
        case Op::relu:
            if (a==Axis::rows && declared=="rows") return Axis::rows;
            break;
        case Op::transpose:
            if (a==Axis::rows && declared=="keys") return Axis::keys;
            break;
        case Op::matmul:
            if (a==Axis::rows && b==Axis::weight && declared=="rows") return Axis::rows;
            if (a==Axis::rows && b==Axis::keys && declared=="scores") return Axis::scores;
            if (a==Axis::probability && b==Axis::rows && declared=="rows") return Axis::rows;
            break;
        case Op::softmax:
            if (a==Axis::rows && declared=="rows") return Axis::rows;
            if (declared=="probability" && (a==Axis::bias || (a==Axis::scores && phase=="replay")))
                return Axis::probability;
            break;
        case Op::add:
        case Op::mul:
            if (a==Axis::weight) std::swap(a,b);
            if (declared=="rows" && a==Axis::rows && (b==Axis::rows || b==Axis::weight))
                return Axis::rows;
            if (op==Op::add && declared=="bias" && a==Axis::scores && b==Axis::weight) {
                if (phase=="append") {
                    auto span=verify_mask(args[0].weight ? args[0] : args[1]);
                    if (!windows.empty() || !scores.empty()) bias_spans.emplace("n"+std::to_string(i),span);
                }
                return Axis::bias;
            }
            break;
        }
        throw std::invalid_argument("invalid prefix proof at node "+std::to_string(i));
    }

    bool direct(const string& id) const { return contiguous && !windows.count(id); }

    void bind(Json& node, const string& id, uint64_t bytes, const string& dtype="bf16") {
        if (!history.count(id)) return;
        states[id]={{"group",groups.size()},{"recovery","replay"}};
        const char* format=direct(id) ? "direct-rows-v1-" : "paged-rows-v1-";
        groups.push_back({{"kind","recurrent"},{"layers",1},{"dtype",dtype},
                          {"bytes_per_token",0},{"bytes_per_seq",bytes},{"format",format+std::to_string(page_rows)+"-"+id}});
        node["reads"]={id};
        node["write"]=id;
    }
};
} // namespace graph

namespace graph {
// Keep the original DAG as evidence. Accept only a producer/consumer pair
// whose intermediate has no second reader or persistent storage.
struct RewritePlan {
    std::map<string,string> sources,consumers;
    std::map<string,std::array<string,3>> projections;
    std::set<string> elided;
    std::map<string,size_t> rotations,sums;
    std::map<string,size_t> parallel;
    // Logical output -> physical producer and width of its first plane.
    std::map<string,std::pair<string,size_t>> second_plane;
    RewritePlan(const Json& graph,const Prefix& prefix) {
        if (!graph.contains("prefix")) return;
        const auto& proof=graph.at("prefix");
        const auto& nodes=graph.at("nodes");
        std::map<string,size_t> uses,indices;
        for (size_t i=0;i<nodes.size();++i) {
            indices.emplace("n"+std::to_string(i),i);
            for (const auto& arg:nodes[i].at("args")) ++uses[arg.get<string>()];
        }
        if (proof.contains("rms_rotary")) {
            const auto& rotations_plan=proof.at("rms_rotary");
            require(prefix.phase=="append" && rotations_plan.is_object() && !rotations_plan.empty(),
                    "invalid RMS rotary plan");
            for (const auto& item:rotations_plan.items()) {
                auto id=item.key(), norm=item.value().get<string>();
                require(indices.count(id) && indices.count(norm),"unknown RMS rotary node");
                auto i=indices.at(id), j=indices.at(norm);
                require(j<i && nodes[i].at("op")=="rotary" && nodes[j].at("op")=="rms" &&
                        nodes[i].at("args").at(0)==norm && uses[norm]==1 && !prefix.history.count(norm),
                        "invalid RMS rotary dependency");
                rotations.emplace(id,j);
                elided.insert(norm);
            }
        }
        if (proof.contains("residual_rms")) {
            const auto& pairs=proof.at("residual_rms");
            require(prefix.greedy && prefix.phase=="append" && pairs.is_object() && !pairs.empty(),
                    "invalid residual RMS plan");
            // Only ordinary additions may read the second plane later.
            std::map<string,size_t> adds;
            for (const auto& node:nodes) if (node.at("op")=="add")
                for (const auto& arg:node.at("args")) ++adds[arg.get<string>()];
            for (const auto& item:pairs.items()) {
                auto id=item.key(), sum=item.value().get<string>();
                require(indices.count(id) && indices.count(sum),"unknown residual RMS node");
                auto i=indices.at(id), j=indices.at(sum);
                const auto& norm=nodes[i];
                require(j+1==i && i+1<nodes.size() && nodes[j].at("op")=="add" &&
                        norm.at("op")=="rms" && !norm.contains("width") && norm.at("args").at(0)==sum &&
                        adds[sum]>0 && uses[sum]==adds[sum]+1 && !elided.count(id) &&
                        !prefix.history.count(id) && !prefix.history.count(sum),
                        "invalid residual RMS dependency");
                sums.emplace(id,j);
                second_plane.emplace(sum,std::make_pair(id,matrix(norm.at("shape"))[1]));
                elided.insert(sum);
            }
        }
        if (proof.contains("parallel_linear")) {
            const auto& pairs=proof.at("parallel_linear");
            require(prefix.greedy && prefix.prefill && pairs.is_object() && !pairs.empty(),
                    "invalid parallel linear plan");
            std::set<string> eligible,claimed;
            for (const auto& node:nodes)
                if (node.at("op")=="partial_rotary" || node.at("op")=="rotary" || node.at("op")=="rms")
                    eligible.insert(node.at("args").at(0).get<string>());
            for (const auto& item:pairs.items()) {
                auto a=item.key(), b=item.value().get<string>();
                require(indices.count(a) && indices.count(b),"unknown parallel linear node");
                auto i=indices.at(a), j=indices.at(b);
                require(i<j && nodes[i].at("op")=="linear" && nodes[j].at("op")=="linear" &&
                        nodes[i].at("args").at(0)==nodes[j].at("args").at(0),
                        "parallel projections need the same input");
                for (const auto& name:{a,b})
                    require(uses[name]==1 && eligible.count(name) && !prefix.history.count(name) &&
                            claimed.insert(name).second,"parallel projection must be private");
                parallel.emplace(a,j);
                second_plane.emplace(b,std::make_pair(a,matrix(nodes[i].at("shape"))[1]));
                elided.insert(b);
            }
        }
        if (!proof.contains("silu_mul")) {
            require(!proof.contains("paired_gates"),"missing SiLU gate bindings");
            return;
        }
        const auto& pairs=graph.at("prefix").at("silu_mul");
        require(pairs.is_object() && !pairs.empty(),"invalid gate plan");
        for (const auto& item:pairs.items()) {
            auto id=item.key(), gate=item.value().get<string>();
            auto i=indices.at(id), j=indices.at(gate);
            const auto& args=nodes[i].at("args");
            require(j<i && nodes[i].at("op")=="mul" && nodes[j].at("op")=="silu" &&
                    args.size()==2 && (args.at(0)==gate || args.at(1)==gate) &&
                    uses[gate]==1 && !prefix.history.count(gate),"invalid gate dependency");
            auto source=nodes[j].at("args").at(0).get<string>();
            auto other=args.at(args.at(0)==gate ? 1 : 0).get<string>();
            require(indices.at(source)<j && indices.at(other)<i && source!=other &&
                    prefix.axes.at(indices.at(other))=="rows" && prefix.axes.at(i)=="rows",
                    "invalid gate inputs");
            sources.emplace(gate,source);
            consumers.emplace(id,gate);
        }
        if (!proof.contains("paired_gates")) return;
        const auto& selected=proof.at("paired_gates");
        require(selected.is_array() && !selected.empty() && prefix.phase=="append",
                "invalid paired gate plan");
        for (const auto& item:selected) {
            auto id=item.get<string>();
            require(consumers.count(id) && !projections.count(id),"unknown or duplicate paired gate");
            const auto& gate=consumers.at(id);
            const auto& left=sources.at(gate);
            const auto& args=nodes.at(indices.at(id)).at("args");
            auto right=args.at(args.at(0)==gate ? 1 : 0).get<string>();
            for (const auto& value:{left,right}) {
                require(nodes.at(indices.at(value)).at("op")=="linear" && uses[value]==1 &&
                        !prefix.history.count(value),"paired projection must be private");
                elided.insert(value);
            }
            const auto& a=nodes.at(indices.at(left)).at("args");
            const auto& b=nodes.at(indices.at(right)).at("args");
            require(a.at(0)==b.at(0),"paired projections need the same input");
            projections.emplace(id,std::array<string,3>{a.at(0),a.at(1),b.at(1)});
        }
    }
};
} // namespace graph
