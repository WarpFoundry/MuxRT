#!/usr/bin/env bash
# Verify the archived lossless execution claim. A successful check only
# reproduces this report, including the negative peer verdict.
set -euo pipefail
cd "$(dirname "$0")"
panel=../../../../benchmarks/decoder_panel
control=../direct-2b-4b
paired=../fused-release/run-4/paired
sha256sum -c captures.sha256
for size in 2 4; do
    jq -se '
        def signature:
          [.quality_sha,.timing_sha,.tokenizer,.rows,
           [(.first[],.repeat[])|[.ids,.token_logprobs]]];
        length==2 and (.[0]|signature)==(.[1]|signature)
    ' "$control/local$size.json" "local$size.json" >/dev/null
done
for graph in pt2 onnx; do
    jq -se '
        . as [$q,$a,$b,$run] |
        $run.quality_sha==$q.panel_sha256 and
        $run.timing_sha==$a.panel_sha256 and $run.timing_sha==$b.panel_sha256 and
        all(($q,$a,$b);.text_tokenizer_sha256==$run.tokenizer and .greedy_verified) and
        ($run.rows|length)==384 and ($run.first|length)==30 and ($run.repeat|length)==30 and
        ([$q.samples[]|[.id,.answer,.local,.local_logprob]]==
         [$run.rows[]|[.id,.answer,.token,.score]]) and
        all($run.rows[];.token==.reverse and .score==.reverse_score) and
        ([($a,$b).samples[].local|[.ids,.token_logprobs]]==
         [($run.first[],$run.repeat[])|[.ids,.token_logprobs]])
    ' "$paired/$graph"/{quality,first,repeat}.json local0.8.json >/dev/null
done
echo "All three captures retained the original tokens and scores."
code=0
matrix=$(bash "$panel/check-sequential.sh" .) || code=$?
[[ $code == 1 ]]
jq -e '.pass==false and [.models[].lost|length]==[2,4] and [.models[].misses|length]==[0,2]' <<<"$matrix" >/dev/null
jq '.models[]|{model,correct,reference,lost,misses}' <<<"$matrix"
