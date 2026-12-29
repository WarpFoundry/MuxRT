#!/usr/bin/env bash
# Describe observed service windows. Never output an acceptance verdict.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected FLARE.jsonl MUXRT.jsonl' >&2;exit 2; }
panel=$(dirname "$0")/../../../evidence/graph-checkpoint/hyperflare-baseline/samples.json
echo "26f97780ddadc6a4ad9678dfcce80284bcb29f97d53d50f2fc792b45fe0a4af6  $panel" | sha256sum -c --strict - >/dev/null
jq -ne --slurpfile panel "$panel" --slurpfile f "$1" --slurpfile m "$2" '
def check($name):
  if length!=45 then error("expected five complete rounds") else
  . as $rows |
  [range(45) as $i | $rows[$i] as $row | ($i/9|floor) as $round |
    ($i%9) as $slot | (if $slot<6 then $slot else $slot+3*$round end) as $sample |
    $row.result as $r | $r.arrival_ns as $t |
    if $row.engine!=$name or $row.round!=$round or $row.sample!=$sample or
       $row.warmup!=($slot<6) or $row.prompt!=$panel[0].samples[$sample].prompt or
       ($r.ids|length)!=16 or ($r.token_logprobs|length)!=16 or
       any($r.ids[];type!="number" or floor!=. or .<0 or .>=248320) or
       any($r.token_logprobs[];type!="number" or .>0 or isfinite==false) or
       ($t|length)!=16 or any($t[];type!="number" or .<=0) or
       any(range(1;16);. as $j|$t[$j]<=$t[$j-1]) or
       ($name=="probe-flare" and ($r.timings.cache_n!=0 or $r.timings.predicted_n!=16 or
           $r.timings.prompt_n!=($row.prompt|length))) or
       ($name=="probe-muxrt" and ($r.device_prefill_ns//0)<=0)
    then error("invalid \($name) row \($i)") else
      select($slot>=6) | {tokens:($row.prompt|length),ttft_ns:$t[0],decode_ns:($t[-1]-$t[0]),
         drafts:($r.timings.draft_n//0),accepted:($r.timings.draft_n_accepted//0)}
    end] end;
def stats:
  if length!=5 then error("incomplete bucket") else
  (map(.ttft_ns)|sort|.[2]) as $first | (map(.decode_ns)|sort|.[2]) as $decode |
  {ttft_ms:($first/1e6),decode_15_ms:($decode/1e6),decode_tok_s:(15e9/$decode),
   drafts:(map(.drafts)|add),accepted:(map(.accepted)|add)} end;
($f|check("probe-flare")) as $a | ($m|check("probe-muxrt")) as $b |
{diagnostic:true,matched:false,rounds:5,buckets:[16,128,512 | . as $n |
    ($a|map(select(.tokens==$n))|stats) as $af |
    ($b|map(select(.tokens==$n))|stats) as $bm |
    {tokens:$n,flare:$af,muxrt:$bm,ttft_muxrt_over_flare:($bm.ttft_ms/$af.ttft_ms),
     decode_rate_muxrt_over_flare:($bm.decode_tok_s/$af.decode_tok_s)}]}'
