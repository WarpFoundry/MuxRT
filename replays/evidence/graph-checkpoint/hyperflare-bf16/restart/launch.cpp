#include <initializer_list>
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static void check(CUptiResult rc) {
    if (rc!=CUPTI_SUCCESS) {
        fprintf(stderr,"CUPTI launch probe failed (%d)\n",int(rc));
        abort();
    }
}
static void CUPTIAPI request(uint8_t** buffer,size_t* size,size_t* count) {
    *size=8u<<20;
    *count=0;
    *buffer=static_cast<uint8_t*>(malloc(*size));
    if(!*buffer) abort();
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t,size_t bytes) {
    CUpti_Activity* activity=nullptr;
    while(bytes) {
        auto rc=cuptiActivityGetNextRecord(buf,bytes,&activity);
        if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if(activity->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto& r=*reinterpret_cast<CUpti_ActivityKernel10*>(activity);
        fprintf(stderr,"launch %lu %u %u %u %dx%dx%d %dx%dx%d %s\n",r.start,r.graphId,r.correlationId,r.streamId,
                r.gridX,r.gridY,r.gridZ,r.blockX,r.blockY,r.blockZ,r.name);
    }
    size_t lost=0;
    check(cuptiActivityGetNumDroppedRecords(ctx,stream,&lost));
    if(lost) abort();
    free(buf);
}
static void finish() {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    fprintf(stderr,"flushed %d\n",getpid());
}
extern "C" int InitializeInjection() {
    check(cuptiActivityRegisterCallbacks(request,complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    if(atexit(finish)) abort();
    return 1;
}
