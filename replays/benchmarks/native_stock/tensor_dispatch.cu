// Compare two launch layouts on BF16 checkpoint rows, preserving the reduction order.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/tensor_timing.hpp>
#include <muxrt/tensor_graph.hpp>
#include <muxrt/cuda_resident_pool.hpp>
#include <muxrt/bf16_vector.cuh>
#include <cmath>
#include <cstring>
#include <iostream>

using namespace muxrt::execution;
using muxrt::Json;
using B = __nv_bfloat16;
using muxrt::cuda::tensor_timing::check;
constexpr unsigned K = MUXRT_WIDTH;
static_assert(K && K % 16 == 0);

__global__ void grouped(const B* w, const B* x, B* y, unsigned rows) {
    const unsigned lane = threadIdx.x % 16;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (row >= rows) return;
    float sum = 0;
    for (unsigned j = lane; j < K; j += 16)
        sum = __fmaf_rn(float(w[row*K+j]), float(x[j]), sum);
    for (int step = 8; step; step /= 2) sum += __shfl_xor_sync(0xffffffff, sum, step);
    if (!lane) y[row] = B(sum);
}

static B reference(const B* w, const B* x) {
    float lanes[16] = {};
    for (unsigned j = 0; j < K; ++j)
        lanes[j%16] = std::fma(float(w[j]), float(x[j]), lanes[j%16]);
    for (unsigned step = 8; step; step /= 2)
        for (unsigned i = 0; i < step; ++i) lanes[i] += lanes[i+step];
    return B(lanes[0]);
}

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) return 1;
    const bool compare = argc == 5;
    const unsigned rows = std::stoul(argv[2]), tokens = 32;
    if (!rows || rows%2 || rows > UINT32_MAX/K) return 1;
    std::vector<B> w(size_t(rows)*K), x(size_t(tokens)*K);
    std::ifstream file(argv[1], std::ios::binary);
    file.read(reinterpret_cast<char*>(w.data()), w.size()*sizeof(B));
    file.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(B));
    if (!file) throw std::runtime_error("short projection input");
    std::vector<B> ref(size_t(rows)*tokens);
    for (unsigned i = 0; i < tokens; ++i)
        for (unsigned j = 0; j < rows; ++j)
            ref[i*rows+j] = reference(w.data()+j*K, x.data()+i*K);

    constexpr size_t MiB = 1<<20;
    auto pool = std::make_shared<muxrt::CudaResidentPool>("cuda:0", (w.size()*2+MiB-1)/MiB + 1);
    auto weights = static_cast<B*>(pool->take(w.size()*2,"projection"));
    check(cudaMemcpy(weights,w.data(),w.size()*2,cudaMemcpyHostToDevice));
    Json plan = Json::parse(R"({"session_mib":{"cuda:0":1},"execution_plan":{"version":1,"states":{},
        "tasks":{"project":{"entry":"decode","phases":{"decode":{"next":["decode"],"terminal":true,
        "nodes":[{"id":"x","op":"input"},{"id":"y","op":"linear","inputs":["x"]}]}}}}}})");
    auto timer = muxrt::cuda::tensor_timing_cache(0, {}, argv[3]);
    unsigned calls[2] = {};
    int mode = 0;
    auto profiles = std::make_shared<TensorProfiles>(1, [&](auto&, uint64_t) -> std::optional<Shape> {
        if (!mode) return {};
        return Shape{K,rows};
    });
    TensorRegistry ops(profiles);
    using Graph = muxrt::cuda::TensorGraph;
    std::shared_ptr<Graph> graphs[2];
    ops.add("input","", [](const ShapeContext& c) { return TensorSpec(DType::BF16,c.domain,{K}); },
        {{"copy", [](auto&,auto&) { return true; },
          [&](const auto& f, const TensorSpec&, void* out) {
              check(cudaMemcpy(out,x.data()+K*(f.position%tokens),K*2,cudaMemcpyHostToDevice));
          }}});
    auto variant = [&](unsigned id) -> TensorVariant {
        auto launch = [&, id](const void* src, void* out) {
            auto input = static_cast<const B*>(src);
            if (id) grouped<<<(rows+7)/8,128>>>(weights,input,static_cast<B*>(out),rows);
            else muxrt::cuda::bf16_vector_product<K><<<rows/2,32>>>(weights,input,static_cast<B*>(out));
            check(cudaGetLastError());
        };
        graphs[id] = std::make_shared<Graph>(1, [launch](const Graph::Bindings& b) {
            launch(b.inputs.at(0).data,b.destination);
        });
        return {id ? "grouped" : "vector", [](auto&,auto&) { return true; },
            [&, id, launch](const auto& f, const TensorSpec& spec, void* out) {
                ++calls[id];
                if (mode == 2) (*graphs[id])(f,spec,out);
                else launch(f.input(0).data(),out);
            }};
    };
    ops.add("linear","", [&](const ShapeContext& c) { return TensorSpec(DType::BF16,c.domain,{rows}); },
            {variant(0),variant(1)},timer);
    std::vector<B> host(rows);
    TensorModel model(plan, ops, [&](auto&, auto&, const Json& req, uint64_t pos, const Tensor& y) -> Decision {
        check(cudaMemcpy(host.data(), y.data(), rows*2, cudaMemcpyDeviceToHost));
        if (std::memcmp(host.data(), ref.data()+rows*(pos%tokens), rows*2))
            throw std::runtime_error("BF16 mismatch");
        return pos+1 == req.at("steps") ? Decision{"",true} : Decision{"decode"};
    }, {}, SessionMemory(plan,"cuda:0",pool,MiB));
    auto run = [&](int steps) {
        auto cursor = model.start("project",{{"steps",steps}});
        for (int i=0;i<steps;++i) cursor->step();
    };
    run(18);
    timer->freeze();
    calls[0] = calls[1] = 0;
    run(tokens);
    if (!timer->stats().hits) throw std::runtime_error("no calibrated selection");
    timer->for_each_result([&](auto&, const auto& medians, size_t winner) {
        if (calls[winner] != tokens) throw std::runtime_error("inconsistent dispatch");
        Json report{{"candidates",{"vector","grouped"}},{"medians_ms",medians},
            {"winner",winner},{"sampled",timer->stats().measured},{"checked_elements",ref.size()},
            {"calls_after_freeze",{calls[0],calls[1]}},{"width",K},{"rows",rows}};
        if (compare) {
            constexpr int rounds = 9;
            auto cursor = model.start("project",{{"steps",tokens*3*(rounds+1)}});
            const char* names[] = {"dynamic", "profile", "graph"};
            for (int r=0; r<=rounds; ++r) {
                for (int i=0; i<3; ++i) {
                    mode = (i+r)%3;
                    auto start = std::chrono::steady_clock::now();
                    for (unsigned j=0; j<tokens; ++j) cursor->step();
                    double us = std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count()/tokens;
                    if (r) report["step_us"][names[mode]].push_back(us);
                }
            }
            auto stats = graphs[winner]->stats();
            if (stats.captures != 1 || stats.replays != (rounds+1)*tokens-1 ||
                profiles->stats.hits != 2*(rounds+1)*tokens-1)
                throw std::runtime_error("unexpected graph or plan cache counts");
            report["profile_hits"] = profiles->stats.hits;
            report["graph_replays"] = stats.replays;
            report["additional_elements"] = ref.size()*3*(rounds+1);
        }
        std::cout << report << '\n';
    });
    pool->release(weights);
}
