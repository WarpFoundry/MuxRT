// Each byte contains one retained matrix column: low nibble = row 0, high nibble = row 1.
#include <edge/forward_worker.hpp>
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
        check(cudaMalloc(&allocation, count * sizeof(float)));
        data = static_cast<float*>(allocation);
    }
    ~Buffer() { cudaFree(data); }
};
struct Blas {
    cublasHandle_t handle{};
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

class Projection final : public edge::ForwardModel {
    Blas blas;
    Buffer weights, input, output;
    int width;
    std::vector<size_t> columns;

    edge::Json project(const std::vector<float>& values) {
        if (values.size() != static_cast<size_t>(width)) throw std::runtime_error("input width mismatch");
        std::vector<float> compact;
        for (const auto col : columns) compact.push_back(values.at(col));
        check(cudaMemcpy(input.data, compact.data(), compact.size()*sizeof(float), cudaMemcpyHostToDevice));
        const float alpha = 1, beta = 0;
        check(cublasSgemv(blas.handle, CUBLAS_OP_N, 2, columns.size(), &alpha, weights.data, 2,
                         input.data, 1, &beta, output.data, 1));
        std::array<float, 2> scores{};
        check(cudaMemcpy(scores.data(), output.data, sizeof(scores), cudaMemcpyDeviceToHost));
        return scores;
    }
    class Series final : public edge::Session {
        Projection& model;
        std::vector<float> reading;
        std::array<float, 2> total{};
        bool last = false;
    public:
        Series(Projection& model, std::vector<float> reading) : model(model), reading(std::move(reading)) {}
        edge::Json step() override {
            auto score = model.project(reading).get<std::array<float, 2>>();
            for (size_t i = 0; i < total.size(); ++i) total[i] += score[i];
            edge::Json progress = {{"phase", "project"}, {"work", {{"unit", "readings"}, {"count", 1}}}};
            if (last) progress["output"] = total;
            else progress["input_boundary"] = {{"update", total}};
            return progress;
        }
        void append(const edge::Json& chunk) override {
            auto next = chunk.at("data").get<std::vector<float>>();
            if (next.size() != static_cast<size_t>(model.width)) throw std::runtime_error("input width mismatch");
            last = chunk.at("end").get<bool>();
            reading = std::move(next);
        }
    };
public:
    explicit Projection(const std::filesystem::path& root) {
        std::ifstream file(root / "weights.json");
        edge::Json spec = edge::Json::parse(file);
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
    std::unique_ptr<edge::Session> open(std::string task, edge::Json input) override {
        if (task == "project-series")
            return std::make_unique<Series>(*this, input.get<std::vector<float>>());
        return ForwardModel::open(std::move(task), std::move(input));
    }
    edge::Json load_report() const override {
        int ordinal;
        check(cudaGetDevice(&ordinal));
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, ordinal));
        return {{"device_name", props.name}, {"worker_pid", getpid()}, {"retained_columns", columns}};
    }
    edge::Json warmup(const edge::Json&) override {
        return {{"zero_projection", project(std::vector<float>(width, 0))}};
    }
    edge::Json predict(const std::string&, const edge::Json& input) override {
        return project(input.get<std::vector<float>>());
    }
};
std::unique_ptr<edge::ForwardModel> load(const std::filesystem::path& root, const edge::Json&) {
    return std::make_unique<Projection>(root);
}
}
int main() { return edge::serve_forward(load); }
