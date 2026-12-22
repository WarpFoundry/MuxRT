// An immutable forward DAG with explicit safe points. The caller owns
// external inputs, device synchronization and final state commitment.
#pragma once
#include "execution_layout.hpp"
#include <functional>
#include <utility>

namespace muxrt::execution {
template<class Value,class Context>
class BlockGraph {
    using Bank = std::vector<std::optional<Value>>;
public:
    struct Inputs {
        const Bank& slots;
        const std::vector<size_t>& arguments;
        const Value& operator[](size_t i) const { return slots.at(arguments.at(i)).value(); }
    };
    using Kernel = std::function<Value(const Context&,Inputs)>;
    class Cursor {
        friend class BlockGraph;
        const BlockGraph* owner=nullptr;
        Bank values;
        size_t next=0;
    public:
        Cursor()=default;
        Cursor(const Cursor&)=delete;
        Cursor& operator=(const Cursor&)=delete;
        bool initial() const { return next==0; }
        bool final_block() const { return owner && next==owner->last_block; }
        Value take() {
            if (!owner || next!=owner->nodes.size()) throw std::logic_error("unfinished block graph");
            Value result=std::move(values[owner->nodes.back().output].value());
            values.clear();
            owner=nullptr;
            next=0;
            return result;
        }
    };
private:
    struct Node {
        std::vector<size_t> inputs;
        Kernel run;
        bool boundary;
        size_t output=0;
        detail::ReleaseRange release;
    };
    std::vector<Node> nodes;
    detail::Releases<detail::ReleaseSlot> releases;
    size_t slots=0,last_block=0;
public:
    BlockGraph()=default;
    BlockGraph(const BlockGraph&)=delete;
    BlockGraph& operator=(const BlockGraph&)=delete;

    size_t add(std::vector<size_t> inputs,Kernel run,bool boundary=false) {
        if (slots || !run) throw std::logic_error("invalid block graph binding");
        for (size_t id:inputs)
            if (id>=nodes.size()) throw std::invalid_argument("forward block graph edge");
        if (!nodes.empty() && nodes.back().boundary) last_block=nodes.size();
        nodes.push_back({std::move(inputs),std::move(run),boundary,0,{}});
        return nodes.size()-1;
    }

    void compile() {
        if (slots || nodes.empty()) throw std::logic_error("invalid block graph compilation");
        slots=releases.compile(nodes,[](const Node& n) { return detail::ReleaseSlot{n.output}; });
    }

    bool advance(Cursor& cursor,const Context& context) const {
        if (!slots || (cursor.owner && cursor.owner!=this) || cursor.next==nodes.size())
            throw std::logic_error("invalid block graph cursor");
        if (!cursor.owner) {
            cursor.values.resize(slots);
            cursor.owner=this;
        }
        while (cursor.next<nodes.size()) {
            const auto& n=nodes[cursor.next];
            cursor.values[n.output].emplace(n.run(context,{cursor.values,n.inputs}));
            for (auto j=n.release.first;j<n.release.end;++j)
                cursor.values[releases.actions[j].slot].reset();
            ++cursor.next;
            if (n.boundary) break;
        }
        return cursor.next==nodes.size();
    }

    Value run(const Context& context) const {
        Cursor cursor;
        while (!advance(cursor,context)) {}
        return cursor.take();
    }
};
} // namespace muxrt::execution
