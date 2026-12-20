// Only use on the stream that launches the measured kernels, outside graph capture.
#pragma once
#include <muxrt/tensor_tuning.hpp>
#include "cuda_device_profile.hpp"
#include "kernel_timing_file.hpp"
#include <memory>
#include <nlohmann/json.hpp>

namespace muxrt::cuda {
namespace tensor_timing {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(handle); }
};
struct Sample {
    Event start, end;
    std::optional<double> poll() const {
        auto status = cudaEventQuery(end.handle);
        if (status == cudaErrorNotReady) return {};
        check(status);
        float ms;
        check(cudaEventElapsedTime(&ms, start.handle, end.handle));
        return ms;
    }
};
} // namespace tensor_timing

inline std::shared_ptr<execution::TensorTuning> tensor_timing_cache(
    cudaStream_t stream, const std::filesystem::path& root, const std::string& artifact,
    size_t capacity = 128,
    std::function<std::string(const std::string&)>* record_name = nullptr) {
    using namespace tensor_timing;
    using Tuning = execution::TensorTuning;
    if (artifact.empty()) throw std::invalid_argument("missing tensor artifact revision");
    muxrt_cuda_device_v1 device{};
    check(inspect_device(device));
    const auto prefix = nlohmann::json::array({"tensor-v2", artifact,
        device_report<nlohmann::json>(device)}).dump();
    // A builder may need to select records for a new cache. Expose only
    // opaque basenames and keep device identity and serialization internal.
    if (record_name) *record_name = [prefix](const std::string& key) {
        return TimingRecord::filename(prefix + key);
    };
    return std::make_shared<Tuning>(
        [stream](const Tuning::Launch& launch) -> Tuning::Poll {
            cudaStreamCaptureStatus status;
            check(cudaStreamIsCapturing(stream, &status));
            if (status != cudaStreamCaptureStatusNone)
                throw std::logic_error("tensor sampling inside CUDA graph capture");
            auto sample = std::make_shared<Sample>();
            check(cudaEventRecord(sample->start.handle, stream));
            launch();
            check(cudaEventRecord(sample->end.handle, stream));
            return [sample] { return sample->poll(); };
        }, capacity,
        [root, prefix](const std::string& key, std::vector<double>& times) {
            TimingRecord file;
            file.bind(root, prefix + key);
            return file.read(times);
        },
        [root, prefix](const std::string& key, const std::vector<double>& times) {
            TimingRecord file;
            file.bind(root, prefix + key);
            file.publish(times);
        });
}
} // namespace muxrt::cuda
