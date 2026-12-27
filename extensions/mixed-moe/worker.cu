#include <muxrt/generation.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/stream_interval.cuh>
#include "decoder.cuh"

namespace mixed_moe {
constexpr unsigned slots=2048;
Json read(const fs::path& path) {
    if (fs::file_size(path)>16u<<20) throw std::invalid_argument("oversized metadata");
    return Json::parse(std::ifstream(path));
}

unsigned context(const Json& options) {
    auto n=options.value("context_tokens",Json(2048u));
    if (!n.is_number_unsigned() || n<1 || n>2048 || options.value("max_sessions",Json(1))!=1)
        throw std::invalid_argument("expected a single session and context 1..2048");
    return n.get<unsigned>();
}

Json inspect(const fs::path& root,const Json& options) {
    auto config=read(root/"config.json");
    if (config.at("model_type")!="qwen4_moe") throw std::invalid_argument("unexpected checkpoint");
    TextDecoder::validate(config.at("text_config"));
    unsigned n=context(options);
    const Layout layout(root);
    if (layout.matrices()!=32047) throw std::invalid_argument("unsupported matrix layout");
    std::set<std::string> files{"config.json","model.safetensors.index.json"};
    auto index=read(root/"model.safetensors.index.json");
    for (const auto& file:index.at("weight_map")) files.insert(file.get<std::string>());
    // 2560 MiB resident arena, 3456 MiB packed expert slots, 384 MiB scratch.
    // One session adds 60 MiB of recurrent matrices and up to 40 MiB of KV.
    return {{"files",files},{"target",{
        {"context",n},{"chunk",std::min(32u,n)},{"max_sessions",1},
        {"opening_timing_input",{{"generate","/input_ids"}}},
        {"resident_mib",{{"$device",muxrt::CudaFixedPool::resident_mib(6400ull<<20)},{"cpu:0",768}}},
        {"work_mib",{{"$device",16}}},{"session_mib",{{"$device",128}}}
    }}};
}

class Worker final : public muxrt::llm::Generation {
    Layout layout_;
    TextDecoder decoder_;
    TextDecoder::Session state_;
    muxrt::cuda::StreamInterval timer_;
    void begin_interval() override { timer_.begin(); }
    std::optional<int64_t> finish_interval_ns() override { return timer_.finish_ns(); }
public:
    Worker(const fs::path& root,unsigned n)
        :Generation({248320,n,1,n,std::min(32u,n),std::min(32u,n)}),
         layout_(root),decoder_(layout_,read(root/"config.json").at("text_config"),slots),
         state_(decoder_,n) {}
    std::vector<std::vector<float>> forward(const std::vector<muxrt::llm::Row>& rows,double) override {
        if (rows.size()!=1) throw std::invalid_argument("single session required");
        const auto& row=rows.front();
        if (!row.cache.committed) state_.reset();
        if (row.cache.committed!=state_.position()) throw std::logic_error("unexpected position");
        std::vector<uint32_t> ids(row.tokens,row.tokens+row.cache.pending);
        try {
            auto scores=decoder_.forward(state_,ids.data(),ids.size());
            if (!row.need_logits) scores.clear();
            std::vector<std::vector<float>> result;
            result.push_back(std::move(scores));
            return result;
        } catch (...) {
            cudaStreamSynchronize(cudaStreamPerThread);
            throw;
        }
    }
};
} // namespace mixed_moe

int main(int argc,char** argv) try {
    using namespace mixed_moe;
    if (argc==4 && std::string(argv[1])=="--inspect") {
        std::cout<<inspect(argv[2],read(argv[3])).dump()<<'\n';
        return 0;
    }
    if (argc!=1) throw std::invalid_argument("expected --inspect MODEL DESCRIPTOR");
    checked(cudaSetDeviceFlags(cudaDeviceScheduleYield));
    muxrt::CudaFixedPool pool(muxrt::CudaFixedPool::Lifetime::LoadOnly);
    return muxrt::serve_model([&](const fs::path& root,const Json& plan) {
        if (plan.at("max_sessions")!=1) throw std::invalid_argument("single session required");
        LoadMemory load(pool);
        return std::make_unique<Worker>(root,context(read(root/"plugin.json")));
    },&pool);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
