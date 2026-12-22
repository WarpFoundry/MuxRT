#!/usr/bin/env bash
set -eu
probe=$(dirname "$0")/memory.awk
measure() { awk -v MODE="$1" -f "$probe"; }
# Two aliases of one physical allocation. Releasing the handle does
# not free the bytes until the second mapping is also removed.
trace='vmm 1 create 10 0 8
vmm 1 map 10 20 8
vmm 1 map 10 30 8
vmm 1 release 10 0 0
vmm 1 unmap 0 20 8
vmm 1 create 10 0 4
vmm 1 release 10 0 0
vmm 1 unmap 0 30 8
flushed 1'
measure vmm <<<"$trace" | jq -e '.peak_bytes==12 and .mappings==2'
pool='allocation 1 0 1 100 3 1 20 8
allocation 1 0 1 101 3 2 20 8
allocation 1 0 1 102 3 1 20 4
allocation 1 0 1 103 3 2 20 4
flushed 1'
measure pool <<<"$pool" | jq -e '.peak_bytes==8 and .allocations==2'
reject() { if measure "$1" >/dev/null 2>&1; then exit 1; fi; }
reject vmm <<<"${trace/unmap 0 30 8/unmap 0 30 4}"
reject pool <<<"${pool/flushed 1/}"
reject pool <<<"${pool/102/099}"
reject pool <<<"${pool/flushed 1/flushed 2}"

residency() { awk -v peer=42 -v cache=/cache/ -f "$(dirname "$0")/residency.awk"; }
samples='42, /bin/flare, 1000
43, /cache/abc/worker, 999
44, /other/worker, 8000
43, /cache/abc/worker, 1001
42, /bin/flare, 990'
residency <<<"$samples" | jq -e '.worker_mib==1001 and .peer_mib==1000 and
    .worker_samples==2 and .peer_samples==2'
for invalid in '42, /bin/flare, 1000' '43, /cache/abc/worker, 1001' \
    "${samples/999/[N\/A]}" "${samples/43,/55,}"; do
    if residency <<<"$invalid" >/dev/null 2>&1; then exit 1; fi
done
