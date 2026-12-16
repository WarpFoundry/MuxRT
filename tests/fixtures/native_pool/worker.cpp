// Minimal ABI 1 CUDA package for live pool recall, restoration and reuse.
#include <muxrt/cuda_resident_pool.hpp>

namespace {
using muxrt::Json;
constexpr uint64_t MiB = 1ull << 20;

void checked(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

void cycle(muxrt::CudaResidentPool& memory, unsigned count) {
    std::vector<void*> blocks;
    for (unsigned i = 0; i < count; ++i) {
        auto* block = memory.take(32 * MiB, "scratch");
        checked(cudaMemset(block, i + 1, 32 * MiB));
        blocks.push_back(block);
    }
    checked(cudaDeviceSynchronize());
    for (auto* block : blocks) memory.recycle(block);
}

struct Invocation final : muxrt::Session {
    muxrt::CudaResidentPool& memory;
    std::string domain;
    unsigned char* data;
    int value;
    bool held, ready = false;

    Invocation(muxrt::CudaResidentPool& memory, const std::string& domain, unsigned char* data,
               int value, bool held)
        : memory(memory), domain(domain), data(data), value(value), held(held) {}

    void append(const Json& chunk) override {
        value += chunk.at("data").get<int>();
        ready = true;
    }
    Json step() override {
        if (held && !ready) {
            Json update = value;
            if (!memory.reclaimable_mib().is_null())
                update = {{"value",value}, {"pid",getpid()}};
            return {{"phase","await"}, {"input_boundary", {{"update",update}}}};
        }
        if (held && memory.grant_bytes() < 128 * MiB) {
            void* unexpected = nullptr;
            try {
                unexpected = memory.take(memory.grant_bytes() - 32 * MiB + 1, "overdraft");
            } catch (const std::runtime_error& err) {
                if (std::string(err.what()).find("quota exceeded") == std::string::npos) throw;
            }
            if (unexpected) throw std::logic_error("allocation exceeded reduced grant");
            return {{"phase","cache_wait"}, {"telemetry", {{"cache_wait_domain",domain},
                                                          {"cache_debt_target_mib",0}}}};
        }
        if (held && !memory.reclaimable_mib().is_null()) {
            cycle(memory, 3);
        } else if (held) {
            // The restored grant must actually be usable alongside the live allocation.
            auto* extra = memory.take(96 * MiB, "continuation");
            checked(cudaMemset(extra, 7, 96 * MiB));
            unsigned char marker = 0;
            checked(cudaMemcpy(&marker, extra, 1, cudaMemcpyDeviceToHost));
            if (marker != 7) throw std::logic_error("continuation write failed");
            memory.release(extra);
        }
        unsigned char last = 0;
        checked(cudaMemcpy(&last, data + 32 * MiB - 1, 1, cudaMemcpyDeviceToHost));
        return {{"phase","finish"}, {"output",held ? value + last : value * last},
                {"telemetry", {{"peak_bytes",memory.high_water_bytes()}}}};
    }
};

class Example final : public muxrt::Model {
    std::string domain;
    bool held;
    muxrt::CudaResidentPool memory;
    unsigned char* data;
public:
    explicit Example(const Json& plan)
        : domain(plan.at("compute").at(0).get<std::string>()), held(plan.at("model") == "held"),
          memory(domain, held ? 128 : 32),
          data(static_cast<unsigned char*>(memory.take(32 * MiB, "state"))) {
        checked(cudaMemset(data, held ? 9 : 2, 32 * MiB));
        const auto warm = plan.at("options").value("warm_blocks", 0u);
        if (warm) cycle(memory, warm);
        checked(cudaDeviceSynchronize());
    }
    muxrt::ResidentPool* resident_pool() override { return &memory; }
    std::unique_ptr<muxrt::Session> open(std::string, Json input) override {
        return std::make_unique<Invocation>(memory, domain, data, input.get<int>(), held);
    }
};
}

int main() {
    return muxrt::serve_model([](const auto&, const muxrt::Json& plan) {
        return std::make_unique<Example>(plan);
    });
}
