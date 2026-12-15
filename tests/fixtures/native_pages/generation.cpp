#include <muxrt/generation.hpp>
#include <cassert>
using namespace muxrt;

struct Counter : llm::Generation {
    Counter() : Generation({8, 8, 2, 2, 3, 4}) {}
    using Generation::free_pages;
    bool fail = false;
    int device_pick = -1;
    double budget = 0;
    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double ms) override {
        budget = ms;
        if (fail) throw std::runtime_error("device failed");
        std::vector<std::vector<float>> result;
        for (auto& row : rows) {
            assert(row.cache.count == (row.cache.committed + row.cache.pending + 1) / 2);
            if (device_pick >= 0 && row.greedy_token) {
                *row.greedy_token = device_pick;
                result.emplace_back();
                continue;
            }
            std::vector<float> scores(8);
            scores[(row.tokens[row.cache.pending - 1] + 1) % 8] = 1;
            result.push_back(scores);
        }
        return result;
    }
};

template<class F>
void rejected(F f) {
    try { f(); assert(false); } catch (const std::exception&) {}
}

int main() {
    Counter model, other;
    Json prompt = {{"input_ids",{1,2,3,4,5}}, {"max_new_tokens",4}};
    rejected([&] { model.open("generate", {{"input_ids",{-1}}, {"max_new_tokens",1}}); });
    rejected([&] { model.open("generate", {{"input_ids",{1,2}}, {"max_new_tokens",8}}); });
    for (auto cap : Json::array({0, -1, 4, 2.5, false, nullptr, "2", 4294967297ULL})) {
        auto bad = prompt;
        bad["prefill_chunk"] = cap;
        rejected([&] { model.open("generate", bad); });
    }
    {
        auto split = prompt;
        split["prefill_chunk"] = 2;
        auto left = model.open("generate", split);
        auto right = model.open("generate", split);
        auto pair = model.step_batch({left.get(), right.get()});
        for (auto& result : pair) {
            auto& row = std::get<Json>(result);
            assert(row["work"]["count"] == 2 && !row.contains("tokens"));
            assert(row["telemetry"]["next_batch_work"]["units"] == 1);
        }
        model.fail = true;
        rejected([&] { model.step_batch({left.get(), right.get()}); });
        assert(model.free_pages() == 6);
        model.fail = false;
        auto retry = left->step();
        assert(retry["work"]["count"] == 1 && retry["telemetry"]["cached_tokens"] == 3);
        assert(retry["telemetry"]["next_batch_work"]["units"] == 2);
        auto final = left->step();
        assert(final["batch_key"] == "decode" && final["tokens"] == 1);
        left->step();
        left->step();
        assert(left->step()["output"]["token_ids"] == Json::array({6,7,0,1}));
    }
    assert(model.free_pages() == 8);
    auto a = model.open("generate", prompt);
    auto b = model.open("generate", prompt);
    rejected([&] { model.open("generate", prompt); });
    rejected([&] { other.step_batch({a.get()}); });
    rejected([&] { model.step_batch({a.get(), b.get()}); });
    assert(model.free_pages() == 8);
    for (auto* state : {a.get(), b.get()}) {
        auto first = state->step();
        assert(first["phase"] == "prefill" && first["batch_key"] == "prefill");
        assert(first["telemetry"]["next_batch_work"]["units"] == 2);
    }
    assert(model.free_pages() == 4);
    model.fail = true;
    rejected([&] { model.step_batch({a.get(), b.get()}); });
    assert(model.free_pages() == 4);
    model.fail = false;
    auto pair = model.step_batch_with_budget({a.get(), b.get()}, 2.5);
    assert(model.budget == 2.5 && model.free_pages() == 2);
    assert(std::get<Json>(pair[0])["batch_key"] == "decode");
    a.reset();
    assert(model.free_pages() == 5);
    assert(b->step()["phase"] == "decode");
    b->step();
    assert(b->step()["output"]["token_ids"] == Json::array({6,7,0,1}));
    b.reset();
    assert(model.free_pages() == 8);
    auto stop = model.open("generate", {{"input_ids",{1}}, {"stop_ids",{2}}, {"max_new_tokens",2}});
    assert(stop->step()["output"]["token_ids"] == Json::array({2}));
    model.device_pick = 8;
    auto fast = model.open("generate", {{"input_ids",{1}}, {"max_new_tokens",1}});
    rejected([&] { fast->step(); });
    model.device_pick = 4;
    assert(fast->step()["output"]["token_ids"] == Json::array({4}));
    fast.reset();
    auto sampled = model.open("generate", {{"input_ids",{1}}, {"temperature",1.0},
                                           {"top_k",1}, {"max_new_tokens",1}});
    assert(sampled->step()["output"]["token_ids"] == Json::array({2}));
}
