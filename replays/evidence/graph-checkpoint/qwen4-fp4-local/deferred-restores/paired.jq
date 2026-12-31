# Input order: control 1, control 2, trial 1, trial 2.
def median: if all(.[];.==null) then null else sort|length as $n| (.[($n/2|floor)]+.[(($n-1)/2|floor)])/2 end;
def identity: del(.ms,.elapsed_ms);
def rate: if (.ms|length)==1 then null else 15000/(.ms[1:]|add) end;
def fields: {ms:.ms[0],rate:rate};
def group:
  {requests:length,
   base_first_ms:(map(.base.ms)|median),trial_first_ms:(map(.trial.ms)|median),
   paired_delta_ms:(map(.trial.ms-.base.ms)|median),
   lower:(map(select(.trial.ms<.base.ms))|length),
   base_decode_tps:(map(.base.rate)|median),trial_decode_tps:(map(.trial.rate)|median)};
if length!=360 or ($control|length)!=90 then error("request count") else . end |
to_entries|map(.key as $i|.value|
    if identity!=($control[$i%90]|identity) or (.ms|length)!=(.token_ids|length)
        or any(.ms[];type!="number" or (isfinite|not) or .<=0)
    then error("invalid timing, output or cache change at \($i)") else . end
) as $all |
[range(180) as $i|{idx:($i%90),base:($all[$i]|fields),trial:($all[$i+180]|fields)}] as $pairs |
{repeated:[range(3) as $j|[$pairs[]|select(.idx>=6 and .idx<21 and .idx%3==$j)]|group],
 development:([$pairs[]|select(.idx>=21 and .idx<45)]|group),
 changing:[range(3) as $j|[$pairs[]|select(.idx>=51 and (.idx-51)%9==$j)]|group]}
