// Arithmetic fixtures only. No framework or model-specific runner.
#include <muxrt/execution_plan.hpp>
#include <cassert>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

using muxrt::Json;
using muxrt::execution::Decision;
using Engine = muxrt::execution::PlanModel<double>;

#ifdef __CUDACC__
__global__ void add(double a, double b, double* out) { *out = a + b; }
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
#endif

static Engine::Kernel bind_op(const std::string& op, const std::string& provider) {
    if (op == "add") {
#ifdef __CUDACC__
        if (provider != "cuda-add") return {};
        double* ptr;
        check(cudaMalloc(&ptr, sizeof(double)));
        std::shared_ptr<double> out(ptr, cudaFree);
        return [out](const Engine::Frame& f) {
            add<<<1,1>>>(f.input(0), f.state(0).value_or(0), out.get());
            check(cudaGetLastError());
            double result;
            check(cudaMemcpy(&result, out.get(), sizeof(result), cudaMemcpyDeviceToHost));
            return result;
        };
#else
        if (provider != "scalar-add") return {};
        return [](const Engine::Frame& f) { return f.input(0) + f.state(0).value_or(0); };
#endif
    }
    if (!provider.empty()) return {};
    if (op == "read")
        return [](const Engine::Frame& f) { return f.request.at("items").at(f.position).get<double>(); };
    if (op == "halve")
        return [](const Engine::Frame& f) { return f.state(0).value() * 0.5; };
    return {};
}

static Decision finish(const std::string& task, const std::string&, const Json& input,
                       uint64_t pos, double result) {
    bool sum = task == "sum";
    size_t limit = sum ? input.at("items").size() : input.at("steps").get<size_t>() + 1;
    if (pos + 1 == limit) return {"", Json{{"value", result}}};
    return {sum ? "scan" : "refine"};
}

int main() {
    return muxrt::serve_model([](const std::filesystem::path&, const Json& plan) {
        return std::make_unique<Engine>(plan, bind_op, finish);
    });
}
