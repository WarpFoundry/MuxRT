// Host-only fork/join DAG. Count allocations during compile(), then time execution separately.
#include <muxrt/block_graph.hpp>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>

static size_t calls, bytes;
void* operator new(std::size_t n) {
    ++calls;
    bytes += n;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using Graph = muxrt::execution::BlockGraph<unsigned, unsigned>;
    for (unsigned depth : {16, 128, 512}) {
        Graph graph;
        auto x = graph.add({}, [](unsigned n, auto) { return n; });
        for (unsigned i = 0; i < depth; ++i) {
            auto a = graph.add({x}, [](auto, auto in) { return in[0] + 1; });
            auto b = graph.add({x}, [](auto, auto in) { return in[0] + 2; });
            x = graph.add({a, b}, [](auto, auto in) { return in[0] + in[1]; });
        }
        calls = bytes = 0;
        graph.compile();
        const auto allocations = calls, requested = bytes;
        unsigned expected = 1;
        for (unsigned i = 0; i < depth; ++i) expected = 2*expected + 3;
        if (graph.run(1) != expected) return 1;
        unsigned sum = 0;
        const unsigned repeats = 2000000 / depth;
        auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < repeats; ++i) sum += graph.run(i);
        auto duration = std::chrono::steady_clock::now() - start;
        std::cout << 3*depth+1 << ' ' << allocations << ' ' << requested << ' '
                  << std::chrono::duration<double,std::nano>(duration).count()/repeats
                  << ' ' << sum << '\n';
    }
}
