#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
git -C ../../../../.. show 27e5f79136105512c3516ddc51206e5676eb3666:extensions/mixed-moe/experts.cuh >"$tmp/experts.cuh"
gzip -dc trial.patch.gz|patch -d "$tmp" -p1 --batch --fuzz=0 -s
sha256sum <"$tmp/experts.cuh" |cmp - source.sha256
gzip -dc {base,trial}{1,2}.jsonl.gz >"$tmp/data"
report(){
    jq -es --slurpfile control <(gzip -dc ../expert-retention/base.jsonl.gz) -f paired.jq
}
report <"$tmp/data" |cmp - paired.json
for edit in '.hits+=1' '.host_restores.prefill+=1' '.logits[0]+=1' '.ms[0]=0';do
    if jq -c "if input_line_number==181 then $edit else . end" "$tmp/data" |report &>/dev/null;then
        echo "accepted $edit" >&2
        exit 1
    fi
done
