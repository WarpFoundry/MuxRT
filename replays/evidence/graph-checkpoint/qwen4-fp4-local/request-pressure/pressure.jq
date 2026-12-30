def median: sort | length as $n | if $n==0 then null else (.[($n-1)/2|floor]+.[$n/2|floor])/2 end;
def delta($k): .scope.after[$k]-.scope.before[$k];
def disk:
  if .scope.before.processes==3 and .scope.after.processes==3 and (.scope.before.read_bytes|type)=="number" and (.scope.after.read_bytes|type)=="number" and delta("read_bytes")>=0
  then delta("read_bytes")/1048576 else null end;
if length!=45 or any(.[]; .scope.before==null or .scope.after==null or
  delta("cpu_us")<0 or delta("io_stall_us")<0 or delta("memory_stall_us")<0)
then error("missing counters or cgroup changed") else . end |
{first_response_s:(.[0].result.arrival_ns[0]/1e9),
 max_swap_mib:(map(.scope.after["memory.swap.current"])|max/1048576),
 peak_anon_mib:(map(.scope.after.anon)|max/1048576),
 measured:(map(select(.warmup==false))|group_by(.prompt|length)|
 map({tokens:(.[0].prompt|length),requests:length,
      disk_samples:(map(disk)|map(select(.!=null))|length),
      median_read_mib:(map(disk)|map(select(.!=null))|median),
      median_io_stall_ms:(map(delta("io_stall_us"))|median/1000),
      median_memory_stall_ms:(map(delta("memory_stall_us"))|median/1000),
      median_cpu_stall_ms:(map(delta("cpu_stall_us"))|median/1000),
      median_scanned_pages:(map(delta("pgscan"))|median)}))}
