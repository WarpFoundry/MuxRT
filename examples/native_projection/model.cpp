// Each byte contains one retained matrix column: low nibble = row 0, high nibble = row 1.
#include <muxrt/forward_worker.hpp>
#include <muxrt/cuda_fixed_pool.hpp>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <array>
#include <fstream>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(status));
}

struct Buffer {
    float* data = nullptr;
    void allocate(size_t count) {
        void* allocation;
        check(cudaMallocAsync(&allocation, count * sizeof(float), 0));
        data = static_cast<float*>(allocation);
    }
    ~Buffer() { if (data) cudaFreeAsync(data, 0); }
};
struct Blas {
    cublasHandle_t handle{};
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

class Projection final : public muxrt::ForwardModel, public muxrt::RequestBatch, public muxrt::StepBatch {
    Blas blas;
    Buffer weights, input, output;
    std::string device;
    int width;
    uint64_t gemm_calls = 0;
    std::vector<size_t> columns;

    void gather(const std::vector<float>& values, std::vector<float>& compact) const {
        if (values.size() != static_cast<size_t>(width)) throw std::invalid_argument("input width mismatch");
        for (const auto col : columns) compact.push_back(values.at(col));
    }

    void gemv() {
        const float alpha = 1, beta = 0;
        check(cublasSgemv(blas.handle, CUBLAS_OP_N, 2, columns.size(), &alpha, weights.data, 2,
                         input.data, 1, &beta, output.data, 1));
    }
    void one_column_gemm() {
        const float alpha = 1, beta = 0;
        check(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 1, columns.size(),
                         &alpha, weights.data, 2, input.data, columns.size(), &beta, output.data, 2));
    }
    void (Projection::*scalar_kernel)() = &Projection::gemv;
    muxrt::Json bindings;
    using Scores = std::array<float, 2>;
    Scores project(const std::vector<float>& values) {
        std::vector<float> compact;
        gather(values, compact);
        check(cudaMemcpy(input.data, compact.data(), compact.size()*sizeof(float), cudaMemcpyHostToDevice));
        (this->*scalar_kernel)();
        std::array<float, 2> scores{};
        check(cudaMemcpy(scores.data(), output.data, sizeof(scores), cudaMemcpyDeviceToHost));
        return scores;
    }
    // Compact valid requests into columns of X and launch one W*X for the dispatch.
    template<class Finish>
    muxrt::BatchRows project_batch(const std::vector<const muxrt::Json*>& readings, Finish finish) {
        std::vector<float> compact;
        std::vector<size_t> positions;
        muxrt::BatchRows rows(readings.size());
        for (size_t i = 0; i < readings.size(); ++i) {
            try {
                gather(readings[i]->get<std::vector<float>>(), compact);
                positions.push_back(i);
            } catch (const muxrt::Json::exception& e) {
                rows[i] = std::string(e.what());
            } catch (const std::invalid_argument& e) {
                rows[i] = std::string(e.what());
            }
        }
        if (positions.empty()) return rows;

        Buffer x, y;
        x.allocate(compact.size());
        y.allocate(2 * positions.size());
        check(cudaMemcpy(x.data, compact.data(), compact.size()*sizeof(float), cudaMemcpyHostToDevice));
        const float alpha = 1, beta = 0;
        check(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, positions.size(), columns.size(),
                         &alpha, weights.data, 2, x.data, columns.size(), &beta, y.data, 2));
        std::vector<Scores> scores(positions.size());
        check(cudaMemcpy(scores.data(), y.data, scores.size()*sizeof(Scores), cudaMemcpyDeviceToHost));
        muxrt::Json telemetry = {{"gemm_call", ++gemm_calls}, {"gemm_rows", positions.size()}};
        for (size_t i = 0; i < positions.size(); ++i) {
            auto progress = finish(positions[i], scores[i]);
            progress["telemetry"] = telemetry;
            rows[positions[i]] = std::move(progress);
        }
        return rows;
    }
    class Readings final : public muxrt::Session {
        Projection& model;
        muxrt::Json samples;
        size_t index = 0;
        Scores total{};
        bool streaming;
    public:
        Readings(Projection& model, muxrt::Json data, bool streaming)
            : model(model), samples(std::move(data)), streaming(streaming) {
            if (!samples.is_array() || samples.empty()) throw std::invalid_argument("expected readings");
        }
        const muxrt::Json& current() const { return samples.at(index); }
        muxrt::Json commit(const Scores& score) {
            for (size_t i = 0; i < total.size(); ++i) total[i] += score[i];
            muxrt::Json progress = {{"phase", "project"}, {"work", {{"unit", "readings"}, {"count", 1}}}};
            if (++index < samples.size()) {
                progress["next_phase"] = "project";
                progress["batch_key"] = "projection";
            } else if (streaming) progress["input_boundary"] = {{"update", total}};
            else progress["output"] = total;
            return progress;
        }
        muxrt::Json step() override { return commit(model.project(current().get<std::vector<float>>())); }
        void append(const muxrt::Json& chunk) override {
            auto next = chunk.at("data").get<std::vector<float>>();
            if (next.size() != static_cast<size_t>(model.width)) throw std::runtime_error("input width mismatch");
            streaming = !chunk.at("end").get<bool>();
            samples = muxrt::Json::array({std::move(next)});
            index = 0;
        }
    };
public:
    Projection(const std::filesystem::path& root, const muxrt::Json& plan)
        : device(plan.at("compute").at(0).get<std::string>()) {
        if (plan.contains("stage_bindings")) {
            const muxrt::Json supported = {{"project", {{"single", "one-column-gemm"}}}};
            if (plan.at("stage_bindings") != supported)
                throw std::invalid_argument("unsupported scalar projection provider");
            scalar_kernel = &Projection::one_column_gemm;
            bindings = supported;
        }
        std::ifstream file(root / "weights.json");
        muxrt::Json spec = muxrt::Json::parse(file);
        width = spec.at("input_width").get<int>();
        columns = spec.at("columns").get<std::vector<size_t>>();
        const auto packed = spec.at("packed_rows").get<std::vector<unsigned>>();
        const float scale = spec.at("scale").get<float>();
        if (width < 1 || columns.size() != packed.size() || columns.empty())
            throw std::runtime_error("invalid packed projection");
        std::vector<float> matrix;
        for (auto byte : packed) {
            for (int shift : {0, 4}) {
                int nibble = (byte >> shift) & 15;
                matrix.push_back((nibble < 8 ? nibble : nibble - 16) * scale);
            }
        }
        weights.allocate(matrix.size());
        input.allocate(columns.size());
        output.allocate(2);
        check(cudaMemcpy(weights.data, matrix.data(), matrix.size()*sizeof(float), cudaMemcpyHostToDevice));
        std::cout << "loaded packed projection\n" << std::flush;
    }
    std::unique_ptr<muxrt::Session> open(std::string task, muxrt::Json input) override {
        if (task == "project-series")
            return std::make_unique<Readings>(*this, muxrt::Json::array({std::move(input)}), true);
        if (task == "project-window")
            return std::make_unique<Readings>(*this, std::move(input), false);
        return ForwardModel::open(std::move(task), std::move(input));
    }
    muxrt::BatchRows predict_batch(const std::string&, const std::vector<muxrt::Json>& inputs) override {
        std::vector<const muxrt::Json*> readings;
        for (const auto& input : inputs) readings.push_back(&input);
        return project_batch(readings, [](size_t, const Scores& scores) {
            return muxrt::Json{{"phase", "forward"}, {"work", {{"unit", "calls"}, {"count", 1}}}, {"output", scores}};
        });
    }
    muxrt::BatchRows step_batch(const std::vector<muxrt::Session*>& sessions) override {
        std::vector<const muxrt::Json*> readings;
        for (auto* state : sessions) readings.push_back(&dynamic_cast<Readings&>(*state).current());
        return project_batch(readings, [&](size_t i, const Scores& score) {
            return static_cast<Readings&>(*sessions[i]).commit(score);
        });
    }
    muxrt::Json resident_pool_bytes() const override {
        // Persistent scalar input/output buffers. Batched X and Y use the granted workspace.
        const size_t bytes = (columns.size() + 2) * sizeof(float);
        return {{device, {{"quota", bytes}, {"allocated", bytes}}}};
    }
    muxrt::Json load_report() const override {
        int ordinal;
        check(cudaGetDevice(&ordinal));
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, ordinal));
        muxrt::Json report = {{"device_name", props.name}, {"worker_pid", getpid()}, {"retained_columns", columns}};
        if (!bindings.is_null()) report["stage_bindings"] = bindings;
        return report;
    }
    muxrt::Json warmup(const muxrt::Json&) override {
        return {{"zero_projection", project(std::vector<float>(width, 0))}};
    }
    muxrt::Json predict(const std::string&, const muxrt::Json& input) override {
        return project(input.get<std::vector<float>>());
    }
};
std::unique_ptr<muxrt::ForwardModel> load(const std::filesystem::path& root, const muxrt::Json& plan) {
    return std::make_unique<Projection>(root, plan);
}
}
int main() {
    muxrt::CudaFixedPool memory;
    return muxrt::serve_model(load, &memory);
}
