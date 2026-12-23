#!/usr/bin/env bash
# Run only on trusted imports, with a compatible native decoder host.
set -euo pipefail
candidate=false
manifest=
prefix=v2-rt
if [[ ${1:-} == --candidate ]]; then
    candidate=true
    shift
elif [[ ${1:-} == --installed ]]; then
    manifest=$(realpath -e "${2:?installed.sha256}")
    prefix=.
    candidate=true
    shift 2
fi
[[ $# == 5 ]] || exit 2
host=$(realpath -e "${1:?installed muxrt}")
stage=$(realpath -e "${2:?directory containing pt2 and onnx checkpoints}")
source_dir=$(realpath -e "${3:?original checkpoint}")
q=$(realpath -e "${4:?questions.json}")
n=${5:?size}
case "$n" in 0.8|2|4) ;; *) exit 2;; esac
here=$(dirname "$(realpath -e "$0")")
ev=$(dirname "$here")
if "$candidate"; then
    manifest=${manifest:-$ev/hyperflare-bf16/partial-prefill/binaries.sha256}
    check_binary() {
        local digest
        digest=$(sha256sum <"$1" | cut -d' ' -f1)
        awk -v want="$prefix/$2" -v hash="$digest" '
            $2==want {seen++; if ($1==hash && NF==2) matched++}
            END {exit !(seen==1 && matched==1)}
        ' "$manifest"
    }
    check_binary "$host" bin/muxrt
    bash "$here/verify.sh" "$n"
fi
pnl=$ev/hyperflare-baseline/samples.json
panel=$ev/hyperflare-bf16/direct-2b-4b/panels.sha256
printf '%s  samples.json\n%s  questions.json\n' "$(sha256sum <"$pnl"|cut -d' ' -f1)" \
    "$(sha256sum <"$q"|cut -d' ' -f1)" | cmp - "$panel"
for item in config.json model.safetensors tokenizer.json; do
    cmp "$stage/pt2/$item" "$stage/onnx/$item"
done
cmp "$source_dir/tokenizer.json" "$stage/pt2/tokenizer.json"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
for kind in pt2 onnx direct;do
 date; path="$stage/$kind"; if [[ $kind == direct ]];then path=$source_dir;fi
 export MUXRT_CACHE="$work/cache-$kind"
 "$host" import "$path" "$work/deploy-$kind" --context-tokens 1024 --max-sessions 1
 mdl=$(jq -er .model "deploy-$kind/package/muxrt_model.json")
 jq -c --arg name "$mdl" --slurpfile panel "$q" '
    def request($ids;$n): {model:$name,task:"generate",input:{input_ids:$ids,max_new_tokens:$n,temperature:0,top_k:1,return_logprobs:true}};
    (([.samples[]|request(.prompt;16)] + [$panel[0].rows[]|request(.tokens;1)]) |
    (. + reverse) | to_entries[] | .value + {id:(.key|tostring)}),
    (16,128,512,513,1009 | . as $n |
      request([range(0;$n)|(.%97)+16];16) + {id:("live-"+($n|tostring))} |
      ., (.id+="-split"|.input.max_new_tokens=1|.input.more_generation=true),
      {sequence:0,end:false,data:{max_new_tokens:7}},
      {sequence:1,end:true,data:{max_new_tokens:8}})
  ' "$pnl" | "$host" stream "$work/deploy-$kind/deploy.json" --reuse >"$kind.live"
  wc -l "$kind.live";test "$(wc -l <"$kind.live")" = 848
  if [[ "$kind" != pt2 ]];then cmp pt2.live "$kind.live";fi
  find "$MUXRT_CACHE" -depth -delete;date
done
if "$candidate"; then
    for kind in pt2 onnx direct; do
        plugin=hybrid
        if [[ $prefix == . && $kind != direct ]]; then plugin=gated-blocks; fi
        check_binary "deploy-$kind/package/worker" "plugins/$plugin/worker"
        gzip -dc "$here/$n.jsonl.gz" | cmp - "$kind.live"
        sha256sum "$kind.live"
    done
else
    bash "$here/verify.sh" "$n" "$work"
fi
