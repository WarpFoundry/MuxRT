// Logical lengths share a physical shape. Only live input values carry the
// logical extent into the graph. Different cursors must never share addresses.
#include <muxrt/tensor_planner.hpp>
#include <muxrt/step_program.hpp>
#include <cassert>
#include <cstring>
#ifdef __CUDACC__
#include <muxrt/cuda_resident_pool.hpp>
#include <muxrt/tensor_graph.hpp>
#include <cuda_bf16.h>
using Scalar = __nv_bfloat16;
static constexpr auto type = muxrt::execution::DType::BF16;
static const std::string domain = "cuda:0";
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
__global__ void twice(const Scalar* input, Scalar* out, unsigned n) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = input[i] + input[i];
}
#else
using Scalar = float;
static constexpr auto type = muxrt::execution::DType::F32;
static const std::string domain = "cpu:0";
#endif
using namespace muxrt::execution;
using muxrt::Json;
using Frame = TensorModel::Frame;
static const muxrt::ShapeBuckets buckets({32, 8, 16});
static uint64_t length(const Json& request, uint64_t pos) {
    return request.at("sizes").at(pos).get<uint64_t>();
}

int main() {
    assert(buckets(1) == 8 && buckets(8) == 8 && buckets(9) == 16);
    try { buckets(33); assert(false); } catch (const std::runtime_error&) {}
    auto profiles = std::make_shared<TensorProfiles>(2,
        [](const Json& request, uint64_t pos) -> std::optional<Shape> {
            if (request.value("dynamic",false)) return {};
            return Shape{buckets(length(request,pos))};
        });
    TensorRegistry ops(profiles);
    unsigned inferred = 0;
    ops.add("pad","",[&](const ShapeContext& c) {
        ++inferred;
        return TensorSpec(type,c.domain,{buckets(length(c.request,c.position))});
    }, {{"upload",[](auto&,auto&) { return true; },
         [](const Frame& f,const TensorSpec& spec,void* output) {
            auto n = length(f.request,f.position);
            std::vector<Scalar> host(spec.elements(),Scalar(0.f));
            for (uint64_t i=0; i<n; ++i)
                host[i] = Scalar(float(f.request.at("base").get<int>()+i+f.position));
#ifdef __CUDACC__
            check(cudaMemcpy(output,host.data(),spec.bytes(),cudaMemcpyHostToDevice));
#else
            std::memcpy(output,host.data(),spec.bytes());
#endif
         }}});
#ifdef __CUDACC__
    auto graph = std::make_shared<muxrt::cuda::TensorGraph>(2, [](const muxrt::cuda::TensorGraph::Bindings& b) {
        twice<<<1,32>>>(static_cast<const Scalar*>(b.inputs.at(0).data),
                        static_cast<Scalar*>(b.destination), b.output.elements());
        check(cudaGetLastError());
    });
    auto pool = std::make_shared<muxrt::CudaResidentPool>(domain,2);
#else
    auto pool = std::make_shared<muxrt::HostFixedArena>();
    pool->prepare({{"domain",domain},{"peak_mib",4},{"outside_pool_mib",0}});
#endif
    ops.add("double","",[](const ShapeContext& c) { return c.input(0); },
        {{"twice",[](auto&,auto&) { return true; },
         [&](const Frame& f,const TensorSpec& spec,void* output) {
#ifdef __CUDACC__
            (*graph)(f,spec,output);
#else
            auto x = static_cast<const Scalar*>(f.input(0).data());
            auto y = static_cast<Scalar*>(output);
            for (uint64_t i=0;i<spec.elements();++i) y[i] = 2*x[i];
#endif
        }}});
    auto finish = [](auto&,auto&,const Json& input,uint64_t pos,const Tensor& t) -> Decision {
        auto n = length(input,pos);
        std::vector<Scalar> result(t.spec().elements());
#ifdef __CUDACC__
        check(cudaMemcpy(result.data(),t.data(),t.spec().bytes(),cudaMemcpyDeviceToHost));
#else
        std::memcpy(result.data(),t.data(),t.spec().bytes());
#endif
        assert(result.size() == buckets(n));
        for (size_t i=0;i<result.size();++i) {
            auto expected = i<n ? 2*(input.at("base").get<int>()+pos+i) : 0;
            assert(float(result[i]) == float(expected));
        }
        if (pos+1 == input.at("sizes").size()) return {"", n};
        return {"compute"};
    };
    Json plan = Json::parse(R"({"execution_plan":{"version":1,"states":{},"tasks":{
        "run":{"entry":"compute","phases":{"compute":{"next":["compute"],"terminal":true,
            "nodes":[{"id":"x","op":"pad"},{"id":"y","op":"double","inputs":["x"]}]}}}}}})");
    plan["session_mib"][domain] = 1;
    TensorModel model(plan,ops,finish,{},SessionMemory(plan,domain,pool,1<<20));
    auto a = model.start("run",{{"sizes",{3,6,7,12,32,8}},{"base",2}});
    auto b = model.start("run",{{"sizes",{5,2}},{"base",50}});
    a->step();
    b->step();
    a->step();
    assert(b->step().at("output")==2);
    a->step();
    assert(inferred==1 && profiles->stats.hits==4);
#ifdef __CUDACC__
    assert(graph->stats().captures==2 && graph->stats().replays==3);
#endif
    a->step();
    a->step();
    assert(a->step().at("output")==8);
    assert(inferred==4 && profiles->stats.evictions==2);
#ifdef __CUDACC__
    assert(graph->stats().evictions==3);
#endif
    a.reset();
    b.reset();
    auto c = model.start("run",{{"sizes",{7,4}},{"dynamic",true},{"base",7}});
    c->step();
    assert(c->step().at("output")==4);
    assert(profiles->stats.bypasses==2 && inferred==6);
#ifdef __CUDACC__
    assert(graph->stats().captures==6 && graph->stats().replays==4);
#endif
}
