# Compare a current native capture with a pinned pair of archived baselines.
# This does not issue a promotion or substitute for fresh alternating runs.
def check($ok; $reason): if $ok then . else error($reason) end;
def median: sort | (.[7] + .[8]) / 2;
def summarize:
  check(length == 2 and all(.[];
    length == 24 and all(to_entries[];
      .value.case == .key + 6 and .value.length == [16,128,512][.key%3]
      and (.value.ids | length == 16 and all(.[]; type=="number" and . >= 0 and floor==.))
      and (.value.first_ms | type=="number" and .>0)
      and (.value.remaining_ms | type=="number" and .>0))); "invalid timing rows")
  | check(map(map(.ids)) | .[0]==.[1]; "unstable timing outputs")
  | add | group_by(.length) | map({tokens:.[0].length,first_ms:(map(.first_ms)|median),decode15_ms:(map(.remaining_ms)|median)});
def bf16:
  .dtype=="torch.bfloat16" and .kv_dtype==.dtype and .head_dtype==.dtype and
  .sequences==1 and .temperature==0 and .prefix==false and .speculative==false and
  .quantization==null and .max_len==640;
def score($labels):
  . as $ids | check(length==384 and all(.[]; type=="number" and .>=0 and floor==.); "invalid answers")
  | [range(384) as $i | select($ids[$i]==$labels.letters[$labels.rows[$i].answer]) | $i];
. as [$native,$labels,$vq,$vt,$sq,$st]
| check(length==6 and ($labels.rows|length)==384 and $labels.prefix==$native.panel_sha256
    and $labels.tokenizer==$native.tokenizer_sha256 and $native.quality.orders==["forward","reverse"]
    and $native.sources.files["package/weights.bin"]==$native.audit.weights_sha256; "native identity mismatch")
| ($native.quality.answers|score($labels)) as $correct
| check(($correct|length)==$native.quality.correct; "incorrect native score")
| {comparison:"historical-only",native:{correct:($correct|length),timing:($native.runs|summarize)},
   references:([["vllm",$vq,$vt],["sglang",$sq,$st]] | map(
    . as [$name,$quality,$perf]
    | check($quality.reference_engine==$name and $perf.reference_engine==$name and
        $quality.panel_sha256==$labels.prefix and $perf.prompts_sha256==$native.prompts_sha256 and
        $perf.generated==16 and ($quality.reference.runtime|bf16 and .max_tokens==1) and
        all([$quality,$perf][];.tokenizer_sha256==$labels.tokenizer and .capacity==640) and
        all([$perf.identity,$quality.identities.onnx,$quality.identities.pt2][];
          .checkpoint_sha256==$native.audit.checkpoint_sha256 and .config_sha256==$native.audit.config_sha256
          and .verified_parameters==$native.audit.verified_parameters); "reference mismatch")
    | ($perf.runs|map(select(.engine==$name))) as $runs
    | check(all($runs[]; .runtime.version==$quality.reference.version and (.runtime.runtime|bf16 and .max_tokens==16)); "reference settings mismatch")
    | ($quality.answers[$name]|score($labels)) as $peer
    | {engine:$name,version:$quality.reference.version,correct:($peer|length),
       native_only_rows:($correct-$peer),peer_only_rows:($peer-$correct),
       timing:($runs|map(.samples)|summarize)}
   ))}
