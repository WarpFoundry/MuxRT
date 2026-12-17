// Single-threaded native runner microbenchmark. Build against either SDK tree.
#include <muxrt/generation.hpp>
#include <cstdlib>
#include <new>

using namespace muxrt;
using Clock = std::chrono::steady_clock;

#ifdef COUNT_ALLOCATIONS
static size_t allocations, bytes;
void* operator new(std::size_t size) {
    if (void* ptr = std::malloc(size ? size : 1)) {
        ++allocations;
        bytes += size;
        return ptr;
    }
    throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
#endif

struct Runner final : llm::Generation {
    Runner() : Generation({128, 2048, 4, 16, 512, 2048}) {}
    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double) override {
        for (const auto& row : rows) {
            if (!row.greedy_token) throw std::runtime_error("missing greedy output");
            *row.greedy_token = (row.tokens[row.cache.pending - 1] + 1) % 128;
        }
        return std::vector<std::vector<float>>(rows.size());
    }
};

static void trial(int width, int cap, bool dump) {
    Runner model;
    std::vector<std::unique_ptr<Session>> sessions;
    std::vector<Session*> states;
    const int steps = 1024;
    for (int i = 0; i < width; ++i) {
        sessions.push_back(model.open("generate", {{"input_ids",std::vector<int>(512,i)},
            {"max_new_tokens",steps + 1}, {"stream",cap == 1}, {"decode_steps",cap}}));
        states.push_back(sessions.back().get());
    }
    model.step_batch(states);
#ifdef COUNT_ALLOCATIONS
    allocations = bytes = 0;
#endif
    auto start = Clock::now();
    for (int i = 0; i < steps; i += cap) {
        auto batch = model.step_batch(states);
        for (auto& reply : batch) {
            const auto& row = std::get<Json>(reply);
            if (row.at("tokens") != cap || row.contains("output") != (i + cap == steps))
                throw std::runtime_error("bad progress");
            if (dump) std::cout << row.dump() << '\n';
        }
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    if (!dump) {
#ifdef COUNT_ALLOCATIONS
        const auto calls = allocations, total = bytes;
#endif
        std::cout << width << ' ' << cap << ' ';
#ifdef COUNT_ALLOCATIONS
        std::cout << calls << ' ' << total;
#else
        std::cout << ns;
#endif
        std::cout << '\n';
    }
}

int main(int argc, char** argv) {
    const bool dump = argc == 2 && std::string(argv[1]) == "--dump";
    for (int width : {1,4})
        for (int cap : {1,4,8}) trial(width, cap, dump);
}
