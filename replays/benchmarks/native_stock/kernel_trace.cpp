// CUDA 13 injection library for replay only. Use one private directory per service.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

static void check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;
    const char *message = nullptr;
    cuptiGetResultString(result, &message);
    fprintf(stderr, "CUPTI failed: %s\n", message);
    abort();
}

static uint64_t CUPTIAPI timestamp() {
    timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
}

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *max_records) {
    *size = 4 << 20;
    *max_records = 0;
    *buffer = static_cast<uint8_t *>(malloc(*size));
    if (!*buffer) abort();
}

static void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buffer,
                              size_t, size_t valid) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/%d.tsv", getenv("MUXRT_TRACE_DIR"), getpid());
    if (n < 0 || size_t(n) >= sizeof(path)) abort();
    FILE *out = fopen(path, "a");
    if (!out) abort();
    FILE *api = nullptr;
    CUpti_Activity *record = nullptr;
    while (valid) {
        auto rc = cuptiActivityGetNextRecord(buffer, valid, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if (record->kind == CUPTI_ACTIVITY_KIND_DRIVER || record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            if (!api) {
                snprintf(path, sizeof(path), "%s/%d.api", getenv("MUXRT_TRACE_DIR"), getpid());
                api = fopen(path, "a");
                if (!api) abort();
            }
            auto *call = reinterpret_cast<CUpti_ActivityAPI *>(record);
            const char *name = nullptr;
            auto domain = record->kind == CUPTI_ACTIVITY_KIND_DRIVER
                ? CUPTI_CB_DOMAIN_DRIVER_API : CUPTI_CB_DOMAIN_RUNTIME_API;
            check(cuptiGetCallbackName(domain, call->cbid, &name));
            fprintf(api, "%llu\t%llu\t%u\t%s\n",
                    (unsigned long long)call->start, (unsigned long long)call->end,
                    call->threadId, name);
            continue;
        }
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto *m = reinterpret_cast<CUpti_ActivityMemcpy6 *>(record);
            fprintf(out, "%llu\t%llu\t%llu\t%u\t@copy\n",
                    (unsigned long long)m->start, (unsigned long long)m->end,
                    (unsigned long long)m->bytes, unsigned(m->copyKind));
            continue;
        }
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            auto *m = reinterpret_cast<CUpti_ActivityMemset4 *>(record);
            fprintf(out, "%llu\t%llu\t%llu\t0\t@set\n",
                    (unsigned long long)m->start, (unsigned long long)m->end,
                    (unsigned long long)m->bytes);
            continue;
        }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto *k = reinterpret_cast<CUpti_ActivityKernel10 *>(record);
        // Opt-in graph identity for repeated-request diagnostics.
        if (getenv("MUXRT_TRACE_GRAPHS")) {
            fprintf(out, "%llu\t%llu\t%u\t%u\t%s\t%u\t%llu\n",
                    (unsigned long long)k->start, (unsigned long long)k->end,
                    k->gridX, k->blockX, k->name, k->graphId,
                    (unsigned long long)k->graphNodeId);
            continue;
        }
        fprintf(out, "%llu\t%llu\t%u\t%u\t%s\n",
                (unsigned long long)k->start, (unsigned long long)k->end,
                k->gridX, k->blockX, k->name);
    }
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
    if (dropped || ferror(out) || fclose(out)) abort();
    if (api && (ferror(api) || fclose(api))) abort();
    free(buffer);
}

extern "C" int InitializeInjection() {
    if (!getenv("MUXRT_TRACE_DIR")) return 0;
    check(cuptiActivityRegisterTimestampCallback(timestamp));
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    if (getenv("MUXRT_TRACE_MEMORY")) {
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET));
    }
    if (getenv("MUXRT_TRACE_API")) {
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));
    }
    check(cuptiActivityFlushPeriod(100));
    atexit([] { cuptiActivityFlushAll(0); });
    return 1;
}
