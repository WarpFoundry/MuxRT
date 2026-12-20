#include <muxrt/block_graph.hpp>
#include <cassert>
#include <memory>

using Value=std::shared_ptr<int>;
using Graph=muxrt::execution::BlockGraph<Value,int>;

template<class F> void reject(F call) {
    try { call(); }
    catch(const std::logic_error&) { return; }
    assert(false);
}

int main() {
    Graph graph,other;
    Graph::Cursor a,b;
    reject([&]{ graph.compile(); });
    reject([&]{ graph.add({0},[](int,auto){return Value{};}); });
    reject([&]{ graph.advance(a,1); });
    std::weak_ptr<int> skip,temporary;
    auto src=graph.add({},[&](int x,auto) {
        auto v=std::make_shared<int>(x);
        skip=v;
        return v;
    });
    auto tmp=graph.add({src},[&](int,auto in) {
        auto v=std::make_shared<int>(*in[0]+1);
        temporary=v;
        return v;
    },true);
    auto y=graph.add({tmp,tmp},[](int,auto in){return std::make_shared<int>(*in[0]+*in[1]);},true);
    graph.add({src,y},[](int,auto in){return std::make_shared<int>(*in[0]+*in[1]);});
    graph.compile();
    reject([&]{ graph.compile(); });
    reject([&]{ graph.add({},[](int,auto){return Value{};}); });
    other.add({},[](int,auto){return Value{};});
    other.compile();
    assert(a.initial() && !graph.advance(a,7));
    assert(!a.initial() && !a.final_block() && !skip.expired() && !temporary.expired());
    reject([&]{ a.take(); });
    reject([&]{ other.advance(a,0); });
    assert(!graph.advance(a,0) && a.final_block() && temporary.expired());
    auto pending=skip;
    assert(!graph.advance(b,2));
    assert(graph.advance(a,0) && pending.expired());
    reject([&]{ graph.advance(a,0); });
    assert(*a.take()==23 && a.initial());
    assert(!graph.advance(b,0) && graph.advance(b,0) && *b.take()==8);
    assert(*graph.run(4)==14);
    {
        Graph::Cursor cancelled;
        assert(!graph.advance(cancelled,1));
        assert(!skip.expired());
    }
    assert(skip.expired() && temporary.expired());
}
