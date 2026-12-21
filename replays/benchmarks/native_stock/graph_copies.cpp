// Optional CUPTI injection for counting synchronous prediction downloads.
// Record only byte counts. Never read tensor contents or CUDA pointers.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>

template<class Params>
static void record(const CUpti_CallbackData* event) {
    const auto& args = *static_cast<const Params*>(event->functionParams);
    if (args.kind != cudaMemcpyDeviceToHost) return;
    auto* file = std::fopen(std::getenv("MUXRT_COPY_TRACE"), "a");
    if (!file) std::abort();
    std::fprintf(file, "%zu\n", args.count);
    std::fclose(file);
}

static void CUPTIAPI trace(void*, CUpti_CallbackDomain, CUpti_CallbackId id, const void* data) {
    auto* event = static_cast<const CUpti_CallbackData*>(data);
    if (event->callbackSite != CUPTI_API_ENTER) return;
    if (id == CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020)
        record<cudaMemcpy_v3020_params>(event);
    if (id == CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000)
        record<cudaMemcpy_ptds_v7000_params>(event);
}

extern "C" int InitializeInjection() {
    if (!std::getenv("MUXRT_COPY_TRACE")) return 0;
    CUpti_SubscriberHandle handle;
    if (cuptiSubscribe(&handle, trace, nullptr) != CUPTI_SUCCESS) return 0;
    return cuptiEnableCallback(1, handle, CUPTI_CB_DOMAIN_RUNTIME_API,
                               CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020) == CUPTI_SUCCESS &&
           cuptiEnableCallback(1, handle, CUPTI_CB_DOMAIN_RUNTIME_API,
                               CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000) == CUPTI_SUCCESS;
}
