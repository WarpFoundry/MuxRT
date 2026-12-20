// Validate the producer's row-dependency proof before admitting any state.
// Equal extents alone do not imply equal semantics (T may equal head width).
#pragma once
namespace graph {

struct Prefix {
    static constexpr uint32_t page_rows=16;
    bool greedy=false;
    uint32_t prefill=0;
    string phase = "forward";
    std::vector<string> axes;
    std::set<string> history;
    std::map<string,string> views;
    Json states = Json::object(), groups = Json::array();

    explicit Prefix(const Json& graph) {
        greedy=graph.contains("generation");
        if (greedy) require(graph.at("generation")=="greedy" && graph.contains("prefix") &&
                            graph.at("prefix").value("page_rows",0)==page_rows,"invalid generation plan");
        if (!graph.contains("prefix")) return;
        const auto& proof = graph.at("prefix");
        if (proof.contains("prefill_rows")) {
            const auto& limit=proof.at("prefill_rows");
            require(greedy && proof.at("fallback").is_null() && limit.is_number_integer() &&
                    limit>0 && limit<=page_rows && limit<=graph.at("nodes").front().at("shape").at(0),
                    "invalid prefill_rows for generation plan");
            prefill=limit.get<uint32_t>();
        }
        axes = proof.at("axes").get<std::vector<string>>();
        const auto& nodes = graph.at("nodes");
        require(axes.size()==nodes.size() && axes.back()=="rows","invalid sequence axes");
        if (!proof.at("fallback").is_null()) {
            require(proof.at("fallback").is_string(),"invalid fallback reason");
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
        if (!greedy) history.insert("n"+std::to_string(nodes.size()-1));
        for (size_t i=0; i<nodes.size(); ++i) {
            if (axes[i]=="keys") {
                auto id="n"+std::to_string(i);
                history.insert(views.count(id) ? views.at(id) : id);
            }
            const auto& n=nodes.at(i);
            if (n.at("op")=="causal_gqa") {
                history.insert(n.at("args").at(1).get<string>());
                history.insert(n.at("args").at(2).get<string>());
            }
            if (n.at("op")=="matmul" && axes[i]=="rows") {
                auto rhs=n.at("args").at(1).get<string>();
                if (!graph.at("constants").contains(rhs)) history.insert(rhs);
            }
        }
    }

    static void verify_mask(const Operand& operand) {
        auto width=operand.shape[0];
        require(operand.weight && width==operand.shape[1],"expected square mask");
        std::vector<uint16_t> row(width);
        for (size_t i=0; i<width; ++i) {
            check(cudaMemcpy(row.data(),operand.weight+i*width,width*2,cudaMemcpyDeviceToHost));
            for (size_t j=0; j<width; ++j)
                require(j>i ? row[j]==0xff80 : (row[j]&0x7f80)!=0x7f80,
                        "unproven causal mask");
        }
    }

    Axis verify(size_t i, Op op, const std::vector<Operand>& args) const {
        if (phase=="forward") return Axis::full;
        auto a=args.empty() ? Axis::full : args[0].axis;
        auto b=args.size()<2 ? Axis::full : args[1].axis;
        const auto& declared=axes.at(i);
        switch (op) {
        case Op::embedding:
        case Op::input:
            if (declared=="rows") return Axis::rows;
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
                if (phase=="append") verify_mask(args[0].weight ? args[0] : args[1]);
                return Axis::bias;
            }
            break;
        }
        throw std::invalid_argument("invalid prefix proof at node "+std::to_string(i));
    }

    void bind(Json& node, const string& id, uint64_t bytes, const string& dtype="bf16") {
        if (!history.count(id)) return;
        states[id]={{"group",groups.size()},{"recovery","replay"}};
        groups.push_back({{"kind","recurrent"},{"layers",1},{"dtype",dtype},
                          {"bytes_per_token",0},{"bytes_per_seq",bytes},{"format","paged-rows-v1-"+std::to_string(page_rows)+"-"+id}});
        node["reads"]={id};
        node["write"]=id;
    }
};
} // namespace graph
