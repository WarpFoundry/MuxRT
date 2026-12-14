// A single causal attention layer with eight tokens. Q/K rows are zero-padded
// to 32 dimensions. Values are one-hot and the readout selects eight channels.
#include <muxrt/generation.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/paged_attention.cuh>
#include <array>
#include <fstream>

namespace {
using namespace muxrt;
constexpr unsigned dim = 32, vocab = 8, width = 4, capacity = 6;
using Vector = std::array<float, dim>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

llm::Limits limits(const Json& plan) {
    const auto sessions = plan.at("max_sessions").get<uint64_t>();
    if (sessions < 1 || sessions > 4 || plan.at("context") != 128 || plan.at("chunk") != 3)
        throw std::invalid_argument("unsupported generation profile");
    return {vocab, 128, static_cast<uint32_t>(sessions), width, 3, capacity};
}

class Tiny final : public llm::Generation {
    // Instance-lifetime blocks are reclaimed by the fixed pool at worker exit.
    float *keys, *values, *q, *k, *v, *out;
    uint32_t* ids;
    cuda::Position* positions;
    std::array<Vector, vocab> queries{}, embeddings{}, readout{};
    Json bindings;
    uint32_t page_count;

public:
    Tiny(ProgramMemory& memory, const std::filesystem::path& root, const Json& plan)
        : Generation(limits(plan)), bindings(plan.at("stage_bindings")), page_count(limits(plan).pages()) {
        if (bindings != Json{{"attention", {{"causal", "native-paged-f32"}}}})
            throw std::invalid_argument("unsupported attention binding");
        std::ifstream file(root / "weights.json");
        auto weights = Json::parse(file);
        for (unsigned token = 0; token < vocab; ++token) {
            for (unsigned d = 0; d < 4; ++d) {
                queries[token][d] = weights.at("query").at(token).at(d).get<float>();
                embeddings[token][d] = weights.at("key").at(token).at(d).get<float>();
            }
            const auto channel = weights.at("value_index").at(token).get<size_t>();
            if (channel >= vocab) throw std::invalid_argument("invalid value index");
            readout[token][channel] = 1;
        }
        auto allocate = [&](unsigned count) {
            return static_cast<float*>(memory.take(count * sizeof(Vector), "attention"));
        };
        keys = allocate(page_count * width);
        values = allocate(page_count * width);
        q = allocate(capacity);
        k = allocate(capacity);
        v = allocate(capacity);
        out = allocate(capacity);
        ids = static_cast<uint32_t*>(memory.take(page_count * sizeof(uint32_t), "page IDs"));
        positions = static_cast<cuda::Position*>(memory.take(capacity * sizeof(cuda::Position), "positions"));
    }

    Json load_report() const override {
        return {{"stage_bindings", bindings}, {"page_count", page_count}, {"page_tokens", width}};
    }

    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double) override {
        std::vector<Vector> query, key, value;
        std::vector<cuda::Position> indices;
        std::vector<uint32_t> pages;
        for (const auto& row : rows) {
            const auto& cache = row.cache;
            const auto start = static_cast<uint32_t>(pages.size());
            pages.insert(pages.end(), cache.ids, cache.ids + cache.count);
            for (uint32_t i = 0; i < cache.pending; ++i) {
                indices.push_back({start, cache.committed + i});
                const int32_t token = row.tokens[i];
                query.push_back(queries.at(token));
                key.push_back(embeddings.at(token));
                value.push_back(readout.at(token));
            }
        }
        if (indices.size() > capacity || pages.size() > page_count)
            throw std::logic_error("invalid attention turn");
        const size_t bytes = query.size() * sizeof(Vector);
        std::vector<Vector> scores(query.size());
        check(cudaMemcpy(q, query.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(k, key.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(v, value.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(positions, indices.data(), indices.size()*sizeof(cuda::Position), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ids, pages.data(), pages.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
        auto status = cuda::paged_attention<dim>(positions, ids, width, q, k, v, keys, values, out,
                                                indices.size(), 1, 1);
        check(cudaStreamSynchronize(nullptr));
        check(status);
        check(cudaMemcpy(scores.data(), out, bytes, cudaMemcpyDeviceToHost));
        std::vector<std::vector<float>> logits(rows.size());
        size_t end = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            end += rows[i].cache.pending;
            const auto& last = scores[end - 1];
            if (rows[i].need_logits) logits[i].assign(last.begin(), last.begin() + vocab);
        }
        return logits;
    }
};
} // namespace

int main() {
    muxrt::CudaFixedPool memory;
    return muxrt::serve_model([&](const std::filesystem::path& root, const muxrt::Json& plan) {
        return std::make_unique<Tiny>(memory, root, plan);
    }, &memory);
}
