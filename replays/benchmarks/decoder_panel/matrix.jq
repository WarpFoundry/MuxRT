# Read two native timing runs, native quality, peer, device, context(s).
def median: sort | if length!=8 then error("expected eight cases") else (.[3]+.[4])/2 end;
def timings:
  if length!=30 or any(to_entries[];
       .value.length!=[16,128,512][.key%3] or
       (.value.ids|length)!=16 or
       (.value.arrival_ns|length!=16 or .!=sort or .[0]<=0))
  then error("bad arrival data") else . end |
  .[6:] | group_by(.length) | map({
      tokens:.[0].length,
      ttft_ms:(map(.arrival_ns[0])|median/1e6),
      decode_ms_per_token:(map(.arrival_ns|.[15]-.[0])|median/15e6)
  });
. as [$a,$b,$q,$v,$gpu] | .[5:] as $ctx |
if $a.host_sha256!=$b.host_sha256 or $a.worker_sha256!=$b.worker_sha256 or
   $a.reference_sha256!=$b.reference_sha256 or
   [$a.samples[].ids]!=[$b.samples[].ids] or
   ($v.runs|length)!=2 or [$v.runs[0][].ids]!=[$v.runs[1][].ids] or
   $q.panel_sha256!=$v.panel_sha256 or $q.total!=384 or
   ($q.answers|length)!=384 or ($v.answers|length)!=384 or
   $q.correct!=([$q.answers[]|select(.correct)]|length) or
   $v.correct!=($v.correct_indices|length) or ($v.correct_indices|unique)!= $v.correct_indices or
   any($v.correct_indices[]; .<0 or .>=384) or
   ($gpu.samples|length)!=30 or
   ($ctx|length)==0 or $ctx[0].capacity!=1024 or
   any($ctx[]; . as $c | .worker_sample_max_mib<=0 or .changed!=[] or
       (.paired|length)!=8 or any(.paired[];.width!=2 or .ids!=$c.serial[(.id|tonumber)%4]))
then error("inconsistent matrix inputs") else . end |
[$q.answers|to_entries[]|.key as $i |
  {id:.value.id,native:.value.correct,peer:($v.correct_indices|index($i)!=null),
   same:(.value.token==$v.answers[$i])}] as $rows |
{model:$model,host:$a.host_sha256,worker:$a.worker_sha256,
 quality:{native:$q.correct,invalid:$q.invalid,peer:$v.correct,
          peer_only:[$rows[]|select(.peer and (.native|not))|.id],
          native_only:[$rows[]|select(.native and (.peer|not))|.id],
          changed:[$rows[]|select(.same|not)|.id]},
 context:[$ctx[]|{capacity,worker_sample_max_mib}],
 device_ms:$gpu.medians_ms,
 native:[$a.samples,$b.samples|timings],
 peer:[$v.runs[]|timings]}
