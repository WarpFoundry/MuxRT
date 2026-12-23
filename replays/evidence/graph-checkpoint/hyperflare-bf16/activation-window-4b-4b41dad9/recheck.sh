#!/usr/bin/env bash
# Exit 1 for a reproduced negative verdict, 2 for an invalid recording.
set -euo pipefail
trap 'exit 2' ERR
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
status=0
for n in 4; do
    for panel in questions holdout; do
        run=$n/$panel
        prior=../installed-graphs-5ea78f6a/$n
        mode=--development
        if [[ $panel == holdout ]]; then
            prior=../holdout-5ea78f6a/$n
            mode=--holdout
        fi
        dest=$work/$run
        mkdir -p "$dest"/{pt2,onnx}
        cp "$run"/{weights,build}.json "$dest/"
        cmp "$prior/options.json" "$run/options.json" || exit 2
        [[ $(awk '$2=="host"{print $1}' "$run/tools.sha256") == "$(awk '$2=="./bin/muxrt"{print $1}' ../installed-0efcfcf2/bundle/installed.sha256)" ]] || exit 2
        for role in pt2-worker onnx-worker; do
            [[ $(awk -v role="$role" '$2==role{print $1}' "$run/tools.sha256") == "$(awk '$2=="production/plugins/hybrid/worker"{print $1}' ../activation-window/workers.sha256)" ]] || exit 2
        done
        jq -se 'map([.checkpoints,.execution])|unique|length==1' "$prior/build.json" "$run/build.json" >/dev/null || exit 2
        jq -r '.shard_sha256 | to_entries[] | "\(.value)  ./weights/\(.key)"' "$run/weights.json" |
            sort | cmp - <(sort "../rebuilt-cores/$n/weights.sha256") || exit 2
        for k in pt2 onnx; do
            cp "$run/$k/peer.identity" "$dest/$k/"
            gzip -dc "$run/$k/peer.json.gz" >"$dest/$k/peer.json" || exit 2
            gzip -dc "$run/$k.json.gz" >"$dest/$k.json" || exit 2
            gzip -dc "$prior/$k.json.gz" | jq -se 'length==2 and .[0].rows==.[1].rows' - "$dest/$k.json" >/dev/null || exit 2
        done
        rc=0
        bash "$b/check-alternating.sh" "$mode" "$dest" >"$dest/result" || rc=$?
        [[ $rc -le 1 ]] && cmp "$dest/result" "$run/comparison.json" || exit 2
        if [[ $rc == 1 ]]; then status=1; fi
        jq -c --arg run "$run" '{
            $run, checks_passed, pass,
            muxrt:([(.pt2,.onnx).local|.forward,.reverse]|unique),
            hyperflare:([(.pt2,.onnx).peer|.forward,.reverse]|unique),
            lost:([.pt2.lost[],.onnx.lost[]]|unique),
            score_changes:.peer.question_scores
        }' "$dest/result"
    done
done
exit "$status"
