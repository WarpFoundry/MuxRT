#!/usr/bin/env bash
set -euo pipefail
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

here=$(dirname "$0")
capacity() { printf '%s\0' flare run --max-concurrency 1 --kv-cache-limit=1024 --kv-cache-extend off \
    --prefix-cache-memory 0 --prefix-cache-disk-limit 0 "$@" | jq -eRs -f "$here/capacity.jq"; }
settings=$(capacity --mtp-draft-tokens 0)
for args in '0 --max-concurrency=1' '0 --kv-cache-limit 512' '1'; do
    if capacity --mtp-draft-tokens $args >/dev/null 2>&1; then exit 1; fi
done
if capacity >/dev/null 2>&1; then exit 1; fi
verdict() {
    local sample='{"interval_ms":10,"worker_mib":100,"peer_mib":100,"worker_samples":5,"peer_samples":5}'
    jq -e --argjson trial false --argjson peer "[$settings]" \
        --argjson local '[{"context":1024,"max_sessions":1}]' \
        --argjson archive '[{"lost":[]}]' \
        --argjson life '[{"progress":[{"cycles":300}],"worker_memory":[{},{}]}]' \
        --argjson p "[$sample]" --argjson o "[$(jq -c "$1" <<<"$sample")]" \
        "${@:2}" -f "$here/bundle-verdict.jq" <<<'{"quality_ok":true,"timing_ok":true}'
}
verdict . | jq -e '.passed and .sampled_memory_ok'
verdict '.worker_mib+=1' | jq -e '(.passed or .sampled_memory_ok)|not'
if verdict '.peer_samples=0' >/dev/null 2>&1; then exit 1; fi

held_verdict() {
    local sample='{"interval_ms":10,"worker_mib":100,"peer_mib":100,"worker_samples":5,"peer_samples":5}'
    verdict . --argjson held "[$1]" --argjson hp "[$sample]" --argjson ho "[$(jq -c "$2" <<<"$sample")]"
}
good='{"quality_ok":true,"timing_ok":true}'
held_verdict "$good" . | jq -e '.passed and .holdout.sampled_memory_ok'
held_verdict "$good" '.worker_mib+=1' | jq -e '(.passed or .sampled_memory_ok)|not'
held_verdict '{"quality_ok":false,"timing_ok":true}' . | jq -e '(.passed or .quality_ok)|not'
held_verdict '{"quality_ok":true,"timing_ok":false}' . | jq -e '(.passed or .timing_ok)|not'
if held_verdict '{}' . >/dev/null 2>&1; then exit 1; fi
if held_verdict "$good" '.peer_samples=0' >/dev/null 2>&1; then exit 1; fi

worker_samples() { awk -v worker_only=1 -v cache=/cache/ -f "$here/residency.awk"; }
worker_samples <<<"$samples" | jq -e '. == {interval_ms:10,worker_mib:1001,worker_samples:2}'
for invalid in '44, /other/worker, 8000' "${samples/999/[N\/A]}" "${samples/43,/55,}"; do
    if worker_samples <<<"$invalid" >/dev/null 2>&1; then exit 1; fi
done
