#!/usr/bin/env bash
# MuxRT-only regression check against the first recorded service round.
set -euo pipefail
cd "$(dirname "$0")"
jq -ne --slurpfile before <(gzip -dc ../flare-local/muxrt.jsonl.gz) \
       --slurpfile wave <(gzip -dc wave.jsonl.gz) --slurpfile tiled <(gzip -dc tiled.jsonl.gz) '
def key: [.engine,.sample,.round,.warmup,.prompt,.result.ids,.result.token_logprobs];
def check:
  . as $rows |
  if length!=9 or any(range(9);. as $i | $rows[$i] as $r |
    ($r|key)!=($before[$i]|key) or ($r.result.ids|length)!=16 or
    ($r.result.token_logprobs|length)!=16 or ($r.result.device_prefill_ns//0)<=0 or
    ($r.result.arrival_ns|length)!=16 or $r.result.arrival_ns[0]<=0 or
    any(range(1;16);. as $j|$r.result.arrival_ns[$j]<=$r.result.arrival_ns[$j-1]))
  then error("incomplete or changed service replay") else . end;
def times:
  .result as $r | $r.arrival_ns as $t |
  {ttft_ms:($t[0]/1e6),decode_tok_s:(15e9/($t[-1]-$t[0])),stream_prefill_ms:($r.device_prefill_ns/1e6)};
($before[:9]|check) as $old | ($wave|check) as $w | ($tiled|check) as $t |
{diagnostic:true,rounds:1,matching_tokens:144,buckets:[range(6;9) as $i |
  {tokens:($old[$i].prompt|length),before:($old[$i]|times),wave:($w[$i]|times),tiled:($t[$i]|times)}]}'
