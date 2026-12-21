#!/bin/sh
# Exercise the installed binary with a deterministic driver on a GPU-free builder.
set -eu
probe=$(realpath "${1:?path to muxrt-cuda-probe}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cc -shared -fPIC -x c - -o "$work/libnvidia-ml.so.1" <<'C'
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
typedef unsigned long long bytes;
typedef struct {unsigned version; bytes total, reserved, free, used;} memory;
typedef struct {unsigned pid; bytes used; unsigned gpu, compute;} process;
static const bytes mib = 1048576;
int nvmlInit_v2(void) {
    if (getenv("TEST_HANG")) sleep(10);
    return 0;
}
int nvmlShutdown(void) {return 0;}
int nvmlDeviceGetCount_v2(unsigned *count) {*count=1;return 0;}
int nvmlDeviceGetHandleByIndex_v2(unsigned index,void **d) {*d=(void*)1;return index;}
int nvmlDeviceGetHandleByUUID(const char *id,void **d) {*d=(void*)1;return strcmp(id,"GPU-ab");}
int nvmlDeviceGetUUID(void *d,char *id,unsigned n) {snprintf(id,n,"GPU-ab");return 0;}
int nvmlDeviceGetMemoryInfo_v2(void *d,memory *m) {
    if (m->version!=0x02000028) return 25;
    m->total=16384*mib;
    m->free=15000*mib+500;
    m->reserved=(getenv("TEST_INVALID") ? 2000 : 512)*mib;
    return 0;
}
int nvmlDeviceGetComputeRunningProcesses_v3(void *d,unsigned *count,process *p) {
    if (*count<33) {*count=33;return 7;}
    *count=2;
    p[0]=(process){123,7*mib+1,0,0};
    p[1]=(process){124,~0ULL,0,0};
    return 0;
}
int nvmlDeviceGetCudaComputeCapability(void *d,int *a,int *b) {*a=12;*b=0;return 0;}
int nvmlDeviceGetName(void *d,char *name,unsigned n) {snprintf(name,n,"Example");return 0;}
int nvmlSystemGetDriverVersion(char *s,unsigned n) {snprintf(s,n,"595");return 0;}
int nvmlSystemGetCudaDriverVersion_v2(int *v) {*v=13020;return 0;}
C
sample() { LD_LIBRARY_PATH="$work" PATH="$work" "$probe" "$@"; }
sample inventory | jq -e '. == {"cuda:GPU-ab":{"capacity":15872,"arch":"sm_120","driver":"595"}}'
sample free | jq -e '. == {"cuda:GPU-ab":15000}'
sample health | jq -e '. == {"cuda:GPU-ab":{"ready":true}}'
sample usage GPU-ab | jq -e '. == {"123":8}'
printf '\n\n' | sample monitor GPU-ab | jq -se '. == [{"queue":"cuda:GPU-ab","unit":"bytes"},{"123":7340033},{"123":7340033}]'
if printf 'x' | sample monitor GPU-ab >/dev/null 2>"$work/error"; then exit 1; fi
grep -q 'invalid sample request' "$work/error"
sample fingerprint GPU-ab | jq -e '. == {"vendor":"nvidia","arch":"sm_120","driver":"595","device":"Example","memory_mib":"16384","runtime":"cuda-13.2"}'
if sample usage GPU-other 2>"$work/error"; then exit 1; fi
grep -q nvmlDeviceGetHandleByUUID "$work/error"
if TEST_INVALID=1 sample inventory 2>"$work/error"; then exit 1; fi
grep -q 'invalid NVML memory' "$work/error"
status=0
TEST_HANG=1 sample health 2>"$work/error" || status=$?
test "$status" -eq 142
