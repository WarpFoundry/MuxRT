// Minimal step-program worker: y = W x for each request, padded to the program's bucket.
// Weights, the per-bucket input/output state and the workspace all come from the fixed grant.
// Built for the CPU reference arena by default, or the private CUDA pool with -DMUXRT_CUDA.
#include <muxrt/step_program.hpp>
#ifdef MUXRT_CUDA
#include <muxrt/cuda_fixed_pool.hpp>
#include <cublas_v2.h>
#endif

#include <cstring>
#include <fstream>

namespace {
#ifdef MUXRT_CUDA
using Memory = muxrt::CudaFixedPool;
constexpr const char* kFormat = "muxrt.step.cuda-blas";
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status " + std::to_string(rc));
}
void copy_in(void* dst, const void* src, size_t n) { check(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
void copy_out(void* dst, const void* src, size_t n) { check(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }
#else
using Memory = muxrt::HostFixedArena;
constexpr const char* kFormat = "muxrt.step.reference";
void copy_in(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
void copy_out(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
#endif
Memory memory;

class Program final : public muxrt::Model {
    muxrt::StepProgram program;
    uint32_t width = 0;
    float *weights = nullptr, *x = nullptr, *y = nullptr;
#ifdef MUXRT_CUDA
    cublasHandle_t blas{};
#endif

public:
    Program(const std::filesystem::path& dir, uint64_t workspace_bytes)
        : program(muxrt::StepProgram::open(dir, kFormat)) {
        std::ifstream in(program.file("weights.bin"), std::ios::binary);
        in.read(reinterpret_cast<char*>(&width), sizeof(width));
        std::vector<float> host(uint64_t(width) * width);
        in.read(reinterpret_cast<char*>(host.data()), host.size() * sizeof(float));
        if (!in || width == 0) throw std::runtime_error("malformed weights.bin");
        const uint64_t rows = program.buckets().back();
        // Load-time staging the program gives back before serving.
        void* staging = memory.take(host.size() * sizeof(float), "staging");
        weights = static_cast<float*>(memory.take(host.size() * sizeof(float), "weights"));
        x = static_cast<float*>(memory.take(rows * width * sizeof(float), "input state"));
        y = static_cast<float*>(memory.take(rows * width * sizeof(float), "output state"));
        void* workspace = memory.take(workspace_bytes, "workspace");
        memory.release(staging);
        copy_in(weights, host.data(), host.size() * sizeof(float));
#ifdef MUXRT_CUDA
        check(cublasCreate(&blas));
        check(cublasSetWorkspace(blas, workspace, workspace_bytes));
#else
        (void)workspace;
#endif
    }
#ifdef MUXRT_CUDA
    ~Program() override { cublasDestroy(blas); }
#endif

    // Runs the step graph of the bucket that holds these rows. Column j of X is request j.
    std::vector<std::vector<float>> step(const std::vector<std::vector<float>>& rows) {
        const auto bucket = program.bucket_for(rows.size());
        std::vector<float> host(uint64_t(bucket) * width, 0.0f);
        for (size_t j = 0; j < rows.size(); ++j) {
            if (rows[j].size() != width) throw std::invalid_argument("input width mismatch");
            std::copy(rows[j].begin(), rows[j].end(), host.begin() + j * width);
        }
        copy_in(x, host.data(), host.size() * sizeof(float));
#ifdef MUXRT_CUDA
        const float one = 1, zero = 0;
        // weights.bin is row-major, so cuBLAS sees W^T; transpose it back.
        check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, bucket, width, &one, weights, width,
                          x, width, &zero, y, width));
#else
        for (uint32_t j = 0; j < bucket; ++j)
            for (uint32_t r = 0; r < width; ++r) {
                float sum = 0;
                for (uint32_t c = 0; c < width; ++c) sum += weights[r * width + c] * x[j * width + c];
                y[j * width + r] = sum;
            }
#endif
        copy_out(host.data(), y, host.size() * sizeof(float));
        std::vector<std::vector<float>> out;
        for (size_t j = 0; j < rows.size(); ++j)
            out.emplace_back(host.begin() + j * width, host.begin() + (j + 1) * width);
        return out;
    }

    std::unique_ptr<muxrt::Session> open(std::string, muxrt::Json input) override;
    muxrt::Json load_report() const override {
        return {{"program", program.receipt(memory)}};
    }
};

class Request final : public muxrt::Session {
    Program& model;
    std::vector<float> input;

public:
    Request(Program& model, std::vector<float> input) : model(model), input(std::move(input)) {}
    muxrt::Json step() override { return {{"phase", "done"}, {"output", model.step({input})[0]}}; }
};

std::unique_ptr<muxrt::Session> Program::open(std::string, muxrt::Json input) {
    return std::make_unique<Request>(*this, input.at("x").get<std::vector<float>>());
}
} // namespace

int main() {
    return muxrt::serve_model(
        [](const std::filesystem::path& dir, const muxrt::Json& plan) {
            const auto& options = plan.at("options");
            return std::make_unique<Program>(dir / options.at("program").get<std::string>(),
                                             options.value("workspace_mib", uint64_t(4)) << 20);
        },
        &memory);
}
