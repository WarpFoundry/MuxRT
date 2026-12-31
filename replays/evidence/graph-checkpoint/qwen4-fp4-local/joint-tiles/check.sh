#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stable(){ jq -c 'del(.elapsed_ms,.ms)'; }
for name in prior1 wide1 wide2 prior2 grid1;do
    gzip -dc "$name.jsonl.gz"|stable|cmp - <(gzip -dc ../matrix-prefill/fixed-speed.jsonl.gz|stable)
done
for name in wide1 wide2 grid1;do
    gzip -dc "prior${name: -1}.jsonl.gz" "$name.jsonl.gz"|jq -es \
        --slurpfile prompts <(gzip -dc ../input-cache/inputs1.jsonl.gz) \
        -f ../matrix-prefill/speed.jq |cmp - "$name.json"
done
here=$PWD
cd ../joint-prefill
report(){
    jq -e --slurpfile labels ../routed-batches/questions-tokens.json \
        --slurpfile control ../grouped-strides/answers.json \
        --slurpfile first ../gb206-replay/first-questions.json \
        --slurpfile second ../gb206-replay/second-questions.json \
        --slurpfile mx ../mx-span/answers.json --slurpfile route ../routed-mma/answers.json \
        --slurpfile terminal <(gzip -dc ../vocabulary-rounding/terminal.json.gz) \
        -f report.jq "$1"
}
picks=$(gzip -dc "$here/product.jsonl.gz" |jq -es -f picks.jq)
report <(echo "$picks") |jq -e '{reference_both,control:.scores.control,trial:.scores.joint}' |cmp - "$here/product.json"
{ head -1 binaries.sha256;sed -n 's/  pin.json$/  plugin.json/p' ../pinned-preload/inputs.sha256
  cat ../matrix-prefill/speed.sha256; } |cmp - "$here/inputs.sha256"
cd "$here"
picks_scores(){ gzip -dc "$1" |jq -c '[.token_ids,.logits]'; }
picks_scores grid.jsonl.gz |cmp - <(picks_scores ../matrix-prefill/fixed-input.jsonl.gz)
bash quality.sh |cmp - quality.json
