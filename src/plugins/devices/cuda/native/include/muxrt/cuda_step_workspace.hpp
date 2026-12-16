#pragma once
#include "cuda_step_workspace.h"
#include <exception>
#include <stdexcept>

namespace muxrt::cuda {
// Program-side adapter for KernelTuning and Bf16PanelPlan. Exceptions stay
// inside the shared object until the worker has scheduled scratch release.
class StepWorkspace {
    const muxrt_cuda_workspace_v1& api;
public:
    explicit StepWorkspace(const muxrt_cuda_workspace_v1& table) : api(table) {}
    uint64_t grant_bytes() const { return api.grant_bytes; }

    template<class Use>
    bool with_workspace(size_t bytes, cudaStream_t stream, Use&& use) const {
        struct Call {
            Use& use;
            std::exception_ptr failure;
        } call{use, {}};
        auto invoke = [](void* user, void* ptr) noexcept {
            auto& c = *static_cast<Call*>(user);
            try { c.use(ptr); }
            catch (...) { c.failure = std::current_exception(); }
        };
        char err[512] = {};
        int rc = api.borrow(api.ctx, bytes, stream, invoke, &call, err, sizeof err);
        if (rc != 0 && rc != 1) throw std::runtime_error(err);
        if (call.failure) std::rethrow_exception(call.failure);
        return rc == 0;
    }
};
} // namespace muxrt::cuda
