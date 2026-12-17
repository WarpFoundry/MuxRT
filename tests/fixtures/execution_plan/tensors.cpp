// Dynamic tensor dispatch on the same cursor. Build with c++ or nvcc.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>
#include <cstring>
#ifdef __CUDACC__
#include <muxrt/cuda_resident_pool.hpp>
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

static void descriptors() {
    TensorSpec padded(DType::BF16, domain, {2,3}, {5,1});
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

static TensorRegistry registry(Counts& counts) {
    TensorRegistry ops;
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
    }, {impl(true), impl(false)});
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

int main() {
    descriptors();
    Counts counts;
    auto ops = registry(counts);
    assert(!ops("double", "other"));
    Json plan = Json::parse(R"({
        "stage_bindings":{"compute":{"math":"local"}},
        "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_seq":524288,
                                 "dtype":"bf16","format":"rows"}]},
        "execution_plan":{"version":1,"states":{"prev":{"group":0,"recovery":"exact"}},
        "tasks":{"run":{"entry":"compute","phases":{"compute":{"next":["compute"],"terminal":true,
        "nodes":[{"id":"x","op":"seed","reads":["prev"]},
                 {"id":"y","op":"double","slot":"math","inputs":["x"],"write":"prev"}]}}}}}})");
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
}
