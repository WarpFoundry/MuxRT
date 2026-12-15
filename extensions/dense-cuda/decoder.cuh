#pragma once
#include "checkpoint.hpp"
#include <muxrt/generation.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include "ops.cuh"
#include "greedy.cuh"
#include "decode_graph.cuh"

namespace dense {
using namespace muxrt;
struct Block {
    Matrix input, post, q, k, v, o, q_norm, k_norm, gate, up, down;
    float *keys, *values;
};

class Decoder : public llm::Generation {
    Shape s;
    bool correct_prefill;
    Matrix embedding, final_norm, head;
    std::vector<Block> layers;
    float *x, *normalized, *q, *k, *v, *attention, *gate, *up, *scores;
    int* tokens;
    Choice* winner;
    Weight* scratch;
    DecodeGraph graph[Shape::sessions];
    muxrt::cuda::Position* positions;
    uint32_t* pages;
    static constexpr unsigned batch = Shape::batch;
    static_assert(sizeof(Weight) == 2 && sizeof(Choice) == 8 && sizeof(int) == 4 &&
                  sizeof(muxrt::cuda::Position) == 8, "update Shape::workspace_bytes");
public:
    template<class Weights>
    Decoder(ProgramMemory& pool, const Weights& cp, const Json& plan, bool correct=true)
        : Generation({cp.shape.vocab, Shape::context, Shape::sessions, Shape::page, Shape::chunk, batch}),
          s(cp.shape), correct_prefill(correct) {
        require(plan.at("context") == s.context && plan.at("max_sessions") <= s.sessions &&
                plan.at("chunk") == s.chunk, "unsupported deployment profile");
        std::vector<char> staging(8*1024*1024);
        auto load = [&](const std::string& name) -> Matrix {
            const auto& tensor = cp.get(name);
            std::ifstream stream(tensor.file, std::ios::binary);
            stream.seekg(tensor.offset);
            auto* dst = static_cast<char*>(pool.take(tensor.bytes, name));
            for (size_t start = 0; start < tensor.bytes;) {
                size_t n = std::min(staging.size(), tensor.bytes - start);
                require(bool(stream.read(staging.data(), n)), "short tensor read " + name);
                check(cudaMemcpy(dst+start, staging.data(), n, cudaMemcpyHostToDevice));
                start += n;
            }
            if (tensor.shape.size() == 2 && packed(tensor.shape[1].template get<unsigned>())) {
                pack<<<tensor.bytes/512,256>>>(reinterpret_cast<Weight*>(dst));
                check(cudaGetLastError());
            }
            return reinterpret_cast<Matrix>(dst);
        };
        auto buffer = [&](size_t n) {
            return static_cast<float*>(pool.take(n*sizeof(float), "decoder buffer"));
        };
        embedding = load("model.embed_tokens");
        head = s.tied ? embedding : load("lm_head");
        final_norm = load("model.norm");
        for (unsigned i = 0; i < s.layers; ++i) {
            auto p = "model.layers." + std::to_string(i) + ".";
            auto a = p + "self_attn.";
            layers.push_back({load(p+"input_layernorm"), load(p+"post_attention_layernorm"),
                load(a+"q_proj"), load(a+"k_proj"), load(a+"v_proj"), load(a+"o_proj"),
                s.qk_norm ? load(a+"q_norm") : nullptr, s.qk_norm ? load(a+"k_norm") : nullptr,
                load(p+"mlp.gate_proj"), load(p+"mlp.up_proj"), load(p+"mlp.down_proj"),
                buffer(s.cache_elements()), buffer(s.cache_elements())});
        }
        x = buffer(batch*s.hidden);
        normalized = buffer(batch*s.hidden);
        q = buffer(batch*s.q_size());
        k = buffer(batch*s.kv_size());
        v = buffer(batch*s.kv_size());
        attention = buffer(batch*s.q_size());
        gate = buffer(batch*s.inner);
        up = buffer(batch*s.inner);
        scratch = static_cast<Weight*>(pool.take(s.scratch_elements()*sizeof(Weight), "projection scratch"));
        scores = buffer(s.vocab);
        winner = static_cast<Choice*>(pool.take(sizeof(Choice), "greedy token"));
        tokens = static_cast<int*>(pool.take(batch*sizeof(int), "tokens"));
        positions = static_cast<muxrt::cuda::Position*>(pool.take(batch*sizeof(muxrt::cuda::Position), "positions"));
        pages = static_cast<uint32_t*>(pool.take(s.sessions*s.context/s.page*sizeof(uint32_t), "pages"));
    }

    Json load_report() const override {
        return {{"layers", s.layers}, {"page_tokens", s.page}, {"weights", "BF16"}};
    }

    // Optional model-side conditioning. Hook launches may be captured by
    // the decode graph and must use persistent device views.
    virtual void condition(float*, const muxrt::cuda::Position*, unsigned) {}
    virtual void heads(unsigned, float* q, float* k, float*, Matrix q_norm, Matrix k_norm,
                       const muxrt::cuda::Position* pos, unsigned n) {
        prepare_heads<<<dim3(n,s.heads+s.kv),s.dim>>>(q,k,q_norm,k_norm,pos,s.heads,s.eps,s.theta);
    }

    void block(const Block& b, unsigned n) {
        unsigned h = s.hidden, qd = s.q_size(), kd = s.kv_size();
        rms<<<n,256>>>(x, b.input, normalized, h, s.eps);
        linear({{b.q,q,qd},{b.k,k,kd},{b.v,v,kd}}, normalized, h, n, false, scratch, correct_prefill);
        heads(unsigned(&b-layers.data()),q,k,v,b.q_norm,b.k_norm,positions,n);
        auto attend = s.dim == 64 ? muxrt::cuda::paged_attention<64> : muxrt::cuda::paged_attention<128>;
        check(attend(positions, pages, s.page, q, k, v, b.keys, b.values, attention,
                     n, s.heads, s.kv, nullptr));
        linear(b.o, attention, x, qd, h, n, true, scratch, correct_prefill);
        rms<<<n,256>>>(x, b.post, normalized, h, s.eps);
        linear({{b.gate,gate,s.inner},{b.up,up,s.inner},{}}, normalized, h, n, false, scratch, correct_prefill);
        swiglu<<<(n*s.inner+255)/256,256>>>(gate, up, n*s.inner);
        linear(b.down, gate, x, s.inner, h, n, true, scratch, correct_prefill);
        check(cudaGetLastError());
    }

    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double budget) override {
        // Preserve the projection arithmetic of each isolated request at
        // the scalar/tensor boundary. Sessions still commit as one batch.
        if (rows.size() == 2) {
            unsigned a = rows[0].cache.pending, b = rows[1].cache.pending;
            if (a+b > scalar_limit && std::min(a,b) <= scalar_limit) {
                auto result = forward({rows[0]}, budget);
                result.push_back(std::move(forward({rows[1]}, budget).front()));
                return result;
            }
        }
        std::vector<int> input;
        std::vector<muxrt::cuda::Position> pos;
        std::vector<uint32_t> ids;
        for (const auto& row : rows) {
            auto& c = row.cache;
            unsigned start = ids.size();
            ids.insert(ids.end(), c.ids, c.ids+c.count);
            for (unsigned j = 0; j < c.pending; ++j) {
                input.push_back(row.tokens[j]);
                pos.push_back({start,c.committed+j});
            }
        }
        unsigned n = input.size();
        require(n && n <= batch && ids.size() <= s.context*s.sessions/s.page, "batch overflow");
        check(cudaMemcpy(tokens, input.data(), n*sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(positions, pos.data(), n*sizeof(muxrt::cuda::Position), cudaMemcpyHostToDevice));
        check(cudaMemcpy(pages, ids.data(), ids.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<std::vector<float>> logits(rows.size());
        try {
            auto launch = [&] {
                embed<<<n,256>>>(embedding,tokens,x,s.hidden);
                condition(x,positions,n);
                for (const auto& b : layers) block(b,n);
            };
            if (n <= Shape::sessions) graph[n-1].run(launch);
            else launch();
            size_t end = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                end += rows[i].cache.pending;
                if (!rows[i].need_logits) continue;
                rms<<<1,256>>>(x+(end-1)*s.hidden, final_norm, normalized, s.hidden, s.eps);
                linear(head, normalized, scores, s.hidden, s.vocab, 1);
                if (rows[i].greedy_token) {
                    Choice pick;
                    check(cudaMemsetAsync(winner, 0, sizeof(Choice)));
                    argmax<<<128,256>>>(scores,s.vocab,winner);
                    check(cudaMemcpy(&pick, winner, sizeof(pick), cudaMemcpyDeviceToHost));
                    *rows[i].greedy_token = int(~unsigned(pick));
                    continue;
                }
                logits[i].resize(s.vocab);
                check(cudaMemcpy(logits[i].data(), scores, s.vocab*sizeof(float), cudaMemcpyDeviceToHost));
            }
            check(cudaDeviceSynchronize());
        } catch (...) {
            cudaDeviceSynchronize();
            throw;
        }
        return logits;
    }
};
} // namespace dense
