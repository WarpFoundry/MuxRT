def med: sort | length as $n | (.[($n/2|floor)]+.[(($n-1)/2|floor)])/2;
def times: {first:.ms[0],decode:(if (.ms|length)==16 then 15000/(.ms[1:]|add) else null end)};
def summary:
 {pairs:length,
  first_ms:[(map(.base.first)|med),(map(.trial.first)|med)],
  delta_ms:map(.trial.first-.base.first)|med,
  faster:map(select(.trial.first<.base.first))|length,
  decode_tps:(if .[0].base.decode==null then null else [(map(.base.decode)|med),(map(.trial.decode)|med)] end)};
if length!=360 then error("expected four native sessions") else . end |
. as $rows |
def pairs($indices):
 [0,1 | . as $r | $indices[] as $i |
  {base:($rows[$r*90+$i]|times),trial:($rows[180+$r*90+$i]|times)}] |summary;
{changing:[range(3) as $k|pairs([range(51+$k;90;9)])],
 repeated:[range(3) as $k|pairs([range(6+$k;21;3)])],
 development:pairs([range(21;45)])}
