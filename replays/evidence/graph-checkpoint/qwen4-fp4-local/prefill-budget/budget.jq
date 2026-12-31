# Diagnostic arithmetic only. Preserve per-request dependencies between costs.
def median: sort | if length==5 then .[2] else error("expected five rounds") end;
def stages($rows;$k):
  [$rows[range(6+$k;45;9)] |
   if .[1]!=[16,128,512][$k] or .[6]!=(.[9:]|add)
   then error("unexpected length or overlapping kernels") else . end |
   {all:.[6], mx:.[9], expert:.[11], residual:(.[6]-.[9]-.[11])}];
. as $rows |
[range(3) as $k |
 stages($rows;$k) as $r |
 $reference[0].device_prefill.buckets[$k] as $b |
 if $b.prompt_tokens!=[16,128,512][$k] or $b.flare_ns<=0 then error("invalid reference") else . end |
 {tokens:$b.prompt_tokens,historical_ms:($b.flare_ns/1e6),
  kernel_ms:($r|map(.all)|median/1e6),
  without_mx_ms:($r|map(.all-.mx)|median/1e6),
  without_experts_ms:($r|map(.all-.expert)|median/1e6),
  residual_ms:($r|map(.residual)|median/1e6),
  combined_speedup_if_other_costs_fixed:($r|map(
    if .residual >= $b.flare_ns then error("insufficient budget") else
      (.mx+.expert)/($b.flare_ns-.residual) end)|median)}]
