#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ref=../matrix-history
strip(){ jq -cS 'del(.ms,.elapsed_ms)'; }
for run in base1 join1 pre1 sel1 cta1 final;do
    gzip -dc "$run.jsonl.gz" |strip |cmp - <(gzip -dc "$ref/s3.jsonl.gz"|strip)
    echo "$run"
    gzip -dc base1.jsonl.gz "$run.jsonl.gz" |jq -ecs \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) -f ../matrix-prefill/speed.jq
done
gzip -dc strict.jsonl.gz live.jsonl.gz |strip |cmp - <(gzip -dc "$ref"/{strict,live}.jsonl.gz|strip)
bash "$ref/check.sh" >/dev/null
gzip -dc service.jsonl.gz |jq -es --slurpfile base <(gzip -dc "$ref/service.jsonl.gz") \
    --slurpfile panel ../../hyperflare-baseline/samples.json -f ../routed-batches/timing.jq
gzip -dc before.tsv.gz |awk -v expected=230 -f trace.awk
gzip -dc after.tsv.gz |awk -v expected=80 -f trace.awk
