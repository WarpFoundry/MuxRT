# Input is the paired graph report. Validate both separately sampled runs.
def positive: type=="number" and isfinite and .>0 and floor==.;
def sample:
    if length!=1 or (.[0] | .interval_ms!=10 or
        ([.worker_mib,.peer_mib,.worker_samples,.peer_samples] | any(.[]; positive|not)))
    then error("incomplete residency sample") else .[0] end;
if $life[0].progress[-1].cycles!=300 or ($life[0].worker_memory|length)!=2
then error("incomplete lifecycle check") else . end |
if ($local|length)!=1 or ($peer|length)!=1 or $local[0].max_sessions!=1 or
   $local[0].context!=1024 or $peer[0].max_concurrency!=1 or $peer[0].kv_limit!=1024 or
   $peer[0].kv_extend!=false or $peer[0].draft_tokens!=0 or
   $peer[0].prefix_memory!=0 or $peer[0].prefix_disk!=0
then error("inconsistent capacity or peer settings") else . end |
. as $development |
.quality_ok = (.quality_ok and ($archive[0].lost==[])) |
{pt2:($p|sample),onnx:($o|sample)} as $residency |
(all($residency[]; .worker_mib<=.peer_mib)) as $memory_ok |
{timing_ok,quality_ok,peer_score_drift,history:$archive[0],original,quality:.pt2.quality,
 cycles:$life[0].progress[-1].cycles,residency:$residency,sampled_memory_ok:$memory_ok,
 passed:(.quality_ok and .timing_ok and $memory_ok)} +
(["direct","windows","panel-windows","fragments"] as $checks |
 if $trial then {trial_checks:$checks}
 elif $ARGS.named.direct==true then {runtime_checks:(["topology"]+$checks)}
 else {} end)
| if ($ARGS.named|has("held")) then
    $ARGS.named.held as $held |
    if ($held|length)!=1 or ($held[0].quality_ok|type)!="boolean" or
       ($held[0].timing_ok|type)!="boolean" then error("incomplete holdout") else . end |
    {pt2:($ARGS.named.hp|sample),onnx:($ARGS.named.ho|sample)} as $memory |
    .development = {quality_ok,timing_ok,sampled_memory_ok} |
    .development.within_run = {pt2:$development.pt2.score_drift,onnx:$development.onnx.score_drift} |
    .holdout = ($held[0] | {timing_ok,quality_ok,peer_score_drift,original,quality:.pt2.quality,
        within_run:{pt2:.pt2.score_drift,onnx:.onnx.score_drift},residency:$memory,sampled_memory_ok:all($memory[]; .worker_mib<=.peer_mib)}) |
    .quality_ok = (.quality_ok and .holdout.quality_ok) |
    .timing_ok = (.timing_ok and .holdout.timing_ok) |
    .sampled_memory_ok = (.sampled_memory_ok and .holdout.sampled_memory_ok) |
    .passed = (.passed and .quality_ok and .timing_ok and .sampled_memory_ok)
  else . end
