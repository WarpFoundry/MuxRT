def med: sort|length as $n | (.[($n/2|floor)] + .[(($n-1)/2|floor)])/2;
def perf:
    {ms:map(.first)|med,tps:map(.rate)|med};
if length!=1080 or any(.[];type!="number" or .<=0) then error("row count") else . end |
. as $t |
[range(90) as $i |
 (if $i<21 then $i*16 elif $i<45 then 336+$i-21 else 360+16*($i-45) end) as $j |
 if ($i<21 or $i>=45) and any(range(1;16);$t[$j+.] <= $t[$j+.-1]) then error("non-increasing clock") else . end |
 {first:$t[$j],rate:(if ($i>=21 and $i<45) then null else 15000/($t[$j+15]-$t[$j]) end)}] as $r |
{repeated:[range(3) as $k|[$r[range(6+$k;21;3)]]|perf],
 changing:[range(3) as $k|[$r[range(51+$k;90;9)]]|perf],
 development:($r[21:45]|map(.first)|med)}
