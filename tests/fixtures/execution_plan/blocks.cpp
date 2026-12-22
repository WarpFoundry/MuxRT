#include <muxrt/block_graph.hpp>
#include <cassert>
#include <memory>
#include <random>

using Value=std::shared_ptr<int>;
using Graph=muxrt::execution::BlockGraph<Value,int>;

template<class F> void reject(F call) {
    try { call(); }
    catch(const std::logic_error&) { return; }
    assert(false);
}

// Compare slot reuse across yields with an evaluator that keeps every result.
static void random_dags() {
    using Graph=muxrt::execution::BlockGraph<unsigned,unsigned>;
    std::mt19937 rng(9981);
    for (unsigned n=1;n<=500;++n) {
        Graph g;
        std::vector<unsigned> expected;
        for (unsigned i=0;i<n;++i) {
            std::vector<size_t> inputs;
            unsigned sum=i+1;
            if (i) for(unsigned k=rng()%8;k;--k) {
                auto idx=rng()%i;
                inputs.push_back(idx);
                sum=sum*17+expected[idx];
            }
            expected.push_back(sum);
            g.add(inputs,[i,k=inputs.size()](unsigned first,auto x) {
                auto v=i+first;
                for(size_t j=0;j<k;++j) v=v*17+x[j];
                return v;
            },rng()%7==0);
        }
        g.compile();
        assert(g.run(1)==expected.back());
    }
}

int main() {
    random_dags();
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
