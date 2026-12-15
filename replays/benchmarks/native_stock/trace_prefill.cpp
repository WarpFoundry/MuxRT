// Optional CUPTI 13 injection library for the standalone W8 replay.
// Only record the grid, block size and timestamps of channel projections.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void CUPTIAPI allocate(uint8_t** data, size_t* size, size_t* limit) {
    *size=4<<20;
    *data=static_cast<uint8_t*>(std::malloc(*size));
    if (!*data) std::abort();
    *limit=0;
}

static void CUPTIAPI collect(CUcontext, uint32_t, uint8_t* data, size_t, size_t valid) {
    auto* file=std::fopen(std::getenv("MUXRT_PROJECTION_TRACE"),"a");
    if (!file) std::abort();
    CUpti_Activity* record=nullptr;
    while (cuptiActivityGetNextRecord(data,valid,&record)==CUPTI_SUCCESS) {
        if (record->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto* k=reinterpret_cast<CUpti_ActivityKernel10*>(record);
        if (k->name && std::strstr(k->name,"dense7channel7prefill"))
            std::fprintf(file,"%llu %llu %d %d %d\n",
                         static_cast<unsigned long long>(k->start),static_cast<unsigned long long>(k->end),
                         k->gridX,k->gridY,k->blockX);
    }
    std::fclose(file);
    std::free(data);
}

extern "C" int InitializeInjection() {
    if (!std::getenv("MUXRT_PROJECTION_TRACE")) return 0;
    if (cuptiActivityRegisterCallbacks(allocate,collect)!=CUPTI_SUCCESS ||
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)!=CUPTI_SUCCESS) return 0;
    std::atexit([] { cuptiActivityFlushAll(1); });
    return 1;
}
