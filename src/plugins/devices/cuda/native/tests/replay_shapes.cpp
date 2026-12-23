#include <muxrt/replay_shapes.hpp>
#include <cassert>
#include <tuple>

struct Graph {
    static inline int live=0, total=0;
    int id=++total;
    Graph() { assert(++live<=4); }
    ~Graph() { --live; }
    Graph(const Graph&)=delete;
};

int main() {
    {
        using Key=std::tuple<int,int,bool>;
        muxrt::cuda::ReplayShapes<Key,Graph> cache;
        auto get=[&](int rows,int slot=0,bool score=false) {
            return cache.find_or_prepare({slot,rows,score});
        };
        assert(!get(13));
        for(int i=0;i<8;++i) assert(!get(32+i));
        assert(!get(13));
        Graph* a=get(13);
        assert(a && !get(13,1) && !get(13,0,true) && !get(14));
        auto* b=get(13,1);
        auto* c=get(13,0,true);
        auto* d=get(14);
        assert(b && c && d && Graph::live==4);
        assert(a==get(13) && b==get(13,1) && c==get(13,0,true) && d==get(14));
        assert(!get(45) && !get(45));
        for(int i=0;i<40;++i) assert(get(13)==a);
        assert(!get(45));
        assert(get(45)->id==5);
        assert(get(13)->id==1);
        assert(!get(13,1));
    }
    assert(!Graph::live);
    {
        muxrt::cuda::ReplayShapes<int,Graph> cache;
        auto get=[&](int rows) { return cache.find_or_prepare(rows); };
        for(int n=1;n<=4;++n) assert(!get(n) && get(n));
        // Do not churn four active graphs even on three consecutive misses.
        for(int n=1;n<=4;++n) assert(get(n));
        for(int i=0;i<3;++i) assert(!get(5));
        assert(get(2) && get(3) && get(4));
        // A pair alone cannot displace a protected graph. A third sighting
        // can now evict the coldest one without disturbing the other three.
        assert(!get(6) && !get(6));
        const int before=Graph::total;
        assert(get(6) && Graph::total==before+1);
        assert(get(2) && get(3) && get(4) && get(6));
        assert(!get(1));
    }
    assert(!Graph::live);
}
