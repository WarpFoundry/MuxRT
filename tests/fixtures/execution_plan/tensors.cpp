// Dynamic tensor dispatch on the same cursor. Build with c++ or nvcc.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>
#include <cstring>
#ifdef __CUDACC__
#include <muxrt/cuda_resident_pool.hpp>
#include <muxrt/tensor_timing.hpp>
#include <cuda_bf16.h>
using Scalar = __nv_bfloat16;
static constexpr auto type = muxrt::execution::DType::BF16;
static const std::string domain = "cuda:0";
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
__global__ void seed(Scalar* out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = Scalar(float(i % 16));
}
template<class T>
__global__ void twice(const T* x, T* out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + x[i];
}
#else
using Scalar = float;
static constexpr auto type = muxrt::execution::DType::F32;
static const std::string domain = "cpu:0";
#endif
using namespace muxrt::execution;
using muxrt::Json;
using Frame = TensorModel::Frame;

template<class E, class F>
static void rejects(F test) {
    try { test(); } catch (const E&) { return; }
    throw std::logic_error("expected rejection");
}

static void scratch_layout() {
    TensorRegistry ops;
    for (auto op:{"a","b","c","d"}) {
        ops.add(op,"",[](const ShapeContext& c){ return TensorSpec(type,c.domain,{1}); },
            {{"copy",[](auto&,auto&){return true;},[](const Frame&,const TensorSpec&,void*){}}});
    }
    auto nodes=Json::parse(R"([
        {"id":"a","op":"a","inputs":[]},
        {"id":"b","op":"b","inputs":[]},
        {"id":"c","op":"c","inputs":["a","a","b"]},
        {"id":"d","op":"d","inputs":["c"]}
    ])");
    std::map<std::string,uint64_t> sizes{{"a",1024},{"b",256},{"c",256},{"d",1024}};
    for (auto key:{"write","reuse"}) {
        auto invalid=nodes;
        invalid[0][key]="dependencies";
        rejects<std::invalid_argument>([&]{bind_scratch(invalid,sizes,ops);});
    }
    for (auto value:{"null","[0,1]","[0,1,0,2]","[0,1,2,2]","[0,1,2,4]","[0,1,2,true]"}) {
        auto invalid=Json::parse(value);
        rejects<std::invalid_argument>([&]{bind_scratch(nodes,sizes,ops,&invalid);});
    }
    auto external=ops;
    auto assignments=Json::parse("[0,1,2,1]");
    auto extra=sizes;
    extra["unknown"]=256;
    rejects<std::invalid_argument>([&]{bind_scratch(nodes,extra,external);});
    uint64_t workspace=UINT64_MAX-2048;
    rejects<std::overflow_error>([&]{bind_scratch(nodes,sizes,external,&assignments,&workspace);});
    assert(workspace==UINT64_MAX-2048 && !external("a","").scratch);
    workspace=512;
    auto explicit_slots=bind_scratch(nodes,sizes,external,&assignments,&workspace);
    assert(workspace==512+1024+1024+256);
    assert((explicit_slots==std::vector<uint64_t>{1024,1024,256}));
    assert(external("b","").scratch==external("d","").scratch);
    auto slots=bind_scratch(nodes,sizes,ops);
    assert((slots==std::vector<uint64_t>{1024,256,256}));
    assert(ops("a","").scratch==ops("d","").scratch);
    assert(ops("c","").scratch!=ops("a","").scratch);
}

static void descriptors() {
    TensorSpec padded(DType::BF16, domain, {2,3}, {5,1});
    auto copy = padded;
    static_assert(std::is_nothrow_copy_constructible_v<TensorSpec>);
    assert(&copy.shape() == &padded.shape() && &copy.strides() == &padded.strides());
    padded = TensorSpec(DType::BF16, domain, {2,3});
    assert(!(copy == padded));
    padded = TensorSpec(DType::BF16, domain, {2,3}, {5,1});
    assert(copy == padded);
    // Equal layouts allocated independently must be equivalent keys. Missing
    // state, stride, dtype, shape and memory domain each distinguish a plan.
    std::set<std::optional<TensorSpec>> keys{
        std::nullopt, copy, padded, TensorSpec(DType::BF16, domain, {2,3}),
        TensorSpec(DType::BF16, domain, {1,3}, {5,1}),
        TensorSpec(DType::F16, domain, {2,3}, {5,1}),
        TensorSpec(DType::BF16, "other", {2,3}, {5,1})};
    assert(keys.size() == 6);
    assert(!padded.contiguous() && padded.bytes() == 16 && padded.elements() == 6);
    TensorSpec transposed(DType::F32, domain, {3,2}, {1,3});
    assert(transposed.bytes() == 24 && !transposed.contiguous());
    assert(TensorSpec(DType::I32, domain, {}).bytes() == 4);
    rejects<std::invalid_argument>([] { TensorSpec bad(type, domain, {2,3}, {1,1}); });
    rejects<std::invalid_argument>([] { TensorSpec bad(type, domain, {0,3}); });
    rejects<std::invalid_argument>([] { TensorSpec bad(type, domain, {2,3}, {1}); });
    rejects<std::overflow_error>([] { TensorSpec bad(type, domain, {UINT64_MAX,2}); });
    rejects<std::overflow_error>([] { TensorSpec bad(type, domain, {UINT64_MAX}); });
    rejects<std::overflow_error>([] { TensorSpec bad(type, domain, {2}, {UINT64_MAX}); });
}

struct Counts { int seed = 0, scalar = 0, paired = 0; };

static TensorRegistry registry(Counts& counts, std::shared_ptr<TensorTuning> tuning = {}) {
    auto profiles = std::make_shared<TensorProfiles>(16,
        [](const Json& req, uint64_t pos) -> std::optional<Shape> {
            return Shape{req.at("widths").at(pos).get<uint64_t>(),
                         req.value("padded", false), req.value("foreign", false),
                         req.value("check_state", true)};
        });
    TensorRegistry ops(profiles);
    ops.add("seed", "", [](const ShapeContext& c) {
        auto width = c.request.at("widths").at(c.position).get<uint64_t>();
        if (c.request.value("check_state", true) && c.position) {
            assert(c.state(0) && c.state(0)->shape().at(1) == c.request.at("widths").at(c.position - 1));
        } else if (c.request.value("check_state", true)) assert(!c.state(0));
        return TensorSpec(type, c.domain, {3, width});
    }, {{"fill", [](auto&, auto&) { return true; },
        [&](const Frame&, const TensorSpec& s, void* out) {
            ++counts.seed;
            auto y = static_cast<Scalar*>(out);
#ifdef __CUDACC__
            seed<<<(s.elements()+255)/256,256>>>(y, s.elements());
            check(cudaGetLastError());
#else
            for (size_t i = 0; i < s.elements(); ++i) y[i] = Scalar(i % 16);
#endif
        }}});
    bool paired = true;
#ifdef __CUDACC__
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    paired = props.major >= 8;
#endif
    auto impl = [&](bool pair) -> TensorVariant {
        return {pair ? "pair" : "scalar",
            [pair, paired](const ShapeContext& ctx, const TensorSpec& s) {
                return ctx.input(0).contiguous() && s.dtype() == type && s.contiguous() &&
                       (!pair || (paired && s.shape().back() % 2 == 0));
            },
            [&, pair](const Frame& f, const TensorSpec& s, void* out) {
                ++(pair ? counts.paired : counts.scalar);
                auto x = static_cast<const Scalar*>(f.input(0).data());
                auto y = static_cast<Scalar*>(out);
                size_t n = s.elements();
#ifdef __CUDACC__
                if (pair) {
                    using Pair = __nv_bfloat162;
                    twice<<<(n/2+255)/256,256>>>(reinterpret_cast<const Pair*>(x),
                                                 reinterpret_cast<Pair*>(y), n/2);
                } else twice<<<(n+255)/256,256>>>(x, y, n);
                check(cudaGetLastError());
#else
                for (size_t i = 0; i < n; ++i) y[i] = x[i] + x[i];
#endif
            }};
    };
    ops.add("double", "local", [](const ShapeContext& c) {
        auto spec = c.input(0);
        if (c.request.value("padded", false))
            return TensorSpec(type, c.domain, spec.shape(), {spec.shape()[1]+1,1});
        if (c.request.value("foreign", false))
            return TensorSpec(type, "other", spec.shape());
        return spec;
    }, {impl(true), impl(false)}, tuning);
    return ops;
}

static std::shared_ptr<muxrt::ProgramMemory> pool() {
#ifdef __CUDACC__
    return std::make_shared<muxrt::CudaResidentPool>(domain, 1);
#else
    auto p = std::make_shared<muxrt::HostFixedArena>();
    p->prepare({{"domain",domain},{"peak_mib",1},{"outside_pool_mib",0}});
    return p;
#endif
}

static Decision finish(const std::string&, const std::string&, const Json& input,
                       uint64_t pos, const Tensor& value) {
    const auto& spec = value.spec();
    std::vector<Scalar> host(spec.elements());
#ifdef __CUDACC__
    check(cudaMemcpy(host.data(), value.data(), spec.bytes(), cudaMemcpyDeviceToHost));
#else
    std::memcpy(host.data(), value.data(), spec.bytes());
#endif
    for (size_t i = 0; i < host.size(); ++i) assert(float(host[i]) == float(2 * (i % 16)));
    if (pos + 1 == input.at("widths").size()) return {"", Json{{"shape",spec.shape()}}};
    return {"compute"};
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    Counts counts;
    if (std::string(argv[1]) == "--worker") {
        return muxrt::serve_model([&](const std::filesystem::path&, const Json& plan) {
            return std::make_unique<TensorModel>(plan, registry(counts), finish,
                TensorModel::AllowReuse{}, SessionMemory(plan, domain, pool(), 1 << 20));
        });
    }
    descriptors();
    scratch_layout();
    auto ops = registry(counts);
    assert(!ops("double", "other"));
    Json plan;
    std::ifstream(argv[1]) >> plan;
    plan["stage_bindings"]["compute"]["math"] = "local";
    plan["session_mib"][domain] = 1;
    if (type == DType::F32) plan["state_spec"]["groups"][0]["dtype"] = "f32";
    auto make = [&] {
        return TensorModel(plan, ops, finish, {}, SessionMemory(plan, domain, pool(), 1 << 20));
    };
    for (auto flag : {"padded", "foreign"}) {
        auto cursor = make().start("run", {{"widths",{4}}, {flag,true}});
        rejects<std::invalid_argument>([&] { cursor->step(); });
        assert(!counts.seed && !cursor->buffer_stats().allocations);
    }
    // Identical current width, but a different previous shape or absent state
    // must select a distinct plan. Same state and shape should skip inference.
    auto state_profiles = ops("seed","").profiles;
    auto old = state_profiles->stats;
    auto stateful = make().start("run", {{"widths",{4,4,4,5,4}}});
    for (int i=0; i<5; ++i) stateful->step();
    assert(state_profiles->stats.misses == old.misses + 4);
    assert(state_profiles->stats.hits == old.hits + 1);
    stateful.reset();
    counts = {};
    auto large = make().start("run", {{"widths",{100000}}});
    rejects<std::length_error>([&] { large->step(); });
    assert(!counts.seed && !large->buffer_stats().allocations);
    large.reset();
    // Two outputs fit. A third live tensor from a previous step must be counted.
    const size_t width = (1 << 17) / sizeof(Scalar);
    auto limited = make().start("run", {{"widths",{width,width}}});
    limited->step();
    rejects<std::length_error>([&] { limited->step(); });
    assert(counts.seed == 1 && limited->buffer_stats().allocations == 2);
    limited.reset();
    // A bad reuse certificate must not silently supply a differently shaped input.
    auto bad = plan;
    bad["execution_plan"]["tasks"]["run"]["phases"]["compute"]["nodes"][0]["reuse"] = "dependencies";
    bad["execution_plan"]["tasks"]["run"]["phases"]["compute"]["nodes"][0].erase("reads");
    TensorModel reuse(bad, ops, finish, [](auto&, auto&) { return true; },
                      SessionMemory(bad, domain, pool(), 1 << 20));
    auto changing = reuse.start("run", {{"widths",{4,4,7}},{"check_state",false}});
    changing->step();
    changing->step();
    rejects<std::invalid_argument>([&] { changing->step(); });
    assert(counts.seed == 2);
    counts = {};
    auto cursor = make().start("run", {{"widths",{4,7,512,513}}});
    for (int i = 0; i < 3; ++i) assert(cursor->step().at("next_phase") == "compute");
    assert(cursor->step().at("output").at("shape") == Json::array({3,513}));
    assert(counts.seed == 4 && counts.scalar + counts.paired == 4);
    bool pairs = true;
#ifdef __CUDACC__
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    pairs = props.major >= 8;
#endif
    assert(counts.paired == (pairs ? 2 : 0));
    if (!pairs) return 0;

    auto trial = [&](std::shared_ptr<TensorTuning> t, int width, int steps) {
        counts = {};
        TensorModel model(plan, registry(counts, t), finish, {},
                          SessionMemory(plan, domain, pool(), 1 << 20));
        auto c = model.start("run", {{"widths",std::vector<int>(steps,width)}});
        for (int i=0; i<steps; ++i) c->step();
        assert(counts.seed == steps && counts.paired + counts.scalar == steps);
    };
    // Deterministic times make the second variant win despite an outlier.
    int measured = 0;
    auto deterministic = std::make_shared<TensorTuning>([&](const TensorTuning::Launch& launch) {
        int before = counts.scalar;
        launch();
        double ms = before == counts.scalar ? 2. : 1.;
        if (++measured == 3) ms = 100.;
        return [ms]() -> std::optional<double> { return ms; };
    }, 1);
    trial(deterministic, 32, 19);
    assert(counts.paired == 8 && counts.scalar == 11 && measured == 16);
    trial(deterministic, 32, 1);
    assert(counts.scalar == 1);
    trial(deterministic, 33, 2);
    assert(counts.scalar == 2 && measured == 16);
    trial(deterministic, 64, 1);
    assert(measured == 17 && deterministic->stats().evicted == 1);
    auto tied = std::make_shared<TensorTuning>(
        [](const auto&) -> TensorTuning::Poll { throw std::logic_error("unexpected sampling"); }, 1,
        [](const auto&, auto& times) { times = {1.,0.97}; return true; });
    std::vector<double> medians;
    assert(tied->cached_winner("tie", 2, medians) == 0);
    assert(!tied->cached_winner("wrong extent", 3, medians));
    assert(!tied->stats().restored && !tied->stats().measured);
    trial(tied, 32, 2);
    assert(counts.paired == 2 && tied->stats().restored == 1);
    deterministic->freeze();
    trial(deterministic, 32, 1);
    assert(counts.paired == 1 && measured == 17);
#ifdef __CUDACC__
    const auto root = std::filesystem::absolute(argv[0]).parent_path() / "tensor-test-cache";
    const auto run_id = std::to_string(getpid());
    auto make_timer = [&](const char* rev) { return muxrt::cuda::tensor_timing_cache(0,root,run_id+rev); };
    auto cold = make_timer("fixture-1");
    trial(cold, 4096, 20);
    assert(cold->stats().measured == 16 && cold->stats().hits == 4);
    int winner = counts.scalar > counts.paired;
    auto warm = make_timer("fixture-1");
    trial(warm, 4096, 2);
    assert(warm->stats().restored == 1 && !warm->stats().measured && counts.scalar == winner * 2);
    auto changed = make_timer("fixture-2");
    trial(changed, 4096, 1);
    assert(changed->stats().measured == 1 && !changed->stats().restored);
#endif
}
