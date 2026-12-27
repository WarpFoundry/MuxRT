#include <muxrt/generation.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/stream_interval.cuh>
#include "decoder.cuh"
#include "execution.hpp"
#include "greedy.hpp"

namespace mixed_moe {
Json read(const fs::path& path) {
    if (fs::file_size(path)>16u<<20) throw std::invalid_argument("oversized metadata");
    return Json::parse(std::ifstream(path));
}


Json inspect(const fs::path& root,const Json& options) {
    auto config=read(root/"config.json");
    if (config.at("model_type")!="qwen4_moe") throw std::invalid_argument("unexpected checkpoint");
    TextDecoder::validate(config.at("text_config"));
    const auto profile=execution(options);
    const Layout layout(root);
    if (profile.fp8_kv) TextDecoder::validate_kv(layout,config);
    if (layout.matrices()!=32047) throw std::invalid_argument("unsupported matrix layout");
    std::set<std::string> files{"config.json","model.safetensors.index.json"};
    auto index=read(root/"model.safetensors.index.json");
    for (const auto& file:index.at("weight_map")) files.insert(file.get<std::string>());
    if (options.contains("execution"))
        for (const auto& name:files)
            if (!options.at("source_sha256").contains(name))
                throw std::invalid_argument("missing plan digest: "+name);
    return {{"files",files},{"target",{
        {"context",profile.context},{"chunk",profile.chunk},{"max_sessions",1},
        {"opening_timing_input",{{"generate","/input_ids"}}},
        {"resident_mib",{{"$device",muxrt::CudaFixedPool::resident_mib(profile.resident_bytes())},{"cpu:0",profile.host_mib()}}},
        {"work_mib",{{"$device",16}}},{"session_mib",{{"$device",128}}}
    }}};
}

class Worker final : public muxrt::llm::Generation {
    Layout layout_;
    TextDecoder decoder_;
    const bool a4_prefill_;
    TextDecoder::Session state_;
    muxrt::cuda::StreamInterval timer_;
    void begin_interval() override { timer_.begin(); }
    std::optional<int64_t> finish_interval_ns() override { return timer_.finish_ns(); }
public:
    Worker(const fs::path& root,Execution profile)
        :Generation({248320,profile.context,1,profile.context,profile.chunk,profile.chunk,1,0,true}),
         layout_(root),decoder_(layout_,read(root/"config.json").at("text_config"),profile.slots,
                                profile.fixed_per_layer,profile.host_slots,profile.fp8_kv,profile.chunk),
         a4_prefill_(profile.a4_prefill),state_(decoder_,profile.context) {
        if (profile.fp8_kv) TextDecoder::validate_kv(layout_,read(root/"config.json"));
    }
    std::vector<std::vector<float>> forward(const std::vector<muxrt::llm::Row>& rows,double) override {
        if (rows.size()!=1) throw std::invalid_argument("single session required");
        const auto& row=rows.front();
        if (!row.cache.committed) state_.reset();
        if (row.cache.committed!=state_.position()) throw std::logic_error("unexpected position");
        std::vector<uint32_t> ids(row.tokens,row.tokens+row.cache.pending);
        try {
            // A final one-token prompt chunk is still a prefill grant.
            auto scores=decoder_.forward(state_,ids.data(),ids.size(),a4_prefill_ && row.pause);
            if (!row.need_logits) scores.clear();
            if (row.greedy_logprob) {
                if (!row.greedy_token) throw std::logic_error("score requires greedy sampling");
                score_greedy(scores,*row.greedy_token,*row.greedy_logprob);
                scores.clear();
            }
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
        return std::make_unique<Worker>(root,execution(read(root/"plugin.json")));
    },&pool);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
