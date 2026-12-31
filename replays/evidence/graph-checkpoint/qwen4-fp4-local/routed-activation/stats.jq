if length!=8 or any(to_entries[]; .key as $i|.value|
  length!=30 or .[0]!=[128,128,256,256][$i%4] or .[1]!=($i%2) or
  .[2]<=0 or .[3]!=.[2]*512 or .[5]>.[2] or .[6]>.[2] or .[7]>.[8] or
  any(.[0:29][];floor!=. or .<0) or (.[29]|isfinite|not)) or
  any(range(4) as $i|[$i,.[$i],.[$i+4]]; .[1][:4]!=.[2][:4] or
      .[1][13:29]!=.[2][13:29] or .[2][4]!=.[2][20])
then error("capture mismatch") else . end |
def summary:
  . as $r | def total($i):[$r[]|.[$i]]|add;
  if total(2)!=3072 then error("route count") else
  {routes:total(2),activation_words:total(2)*512,activation_diffs:total(4),
   matched_activations:total(5),matched_outputs:total(6),
   output_words:total(2)*2048,output_diffs:total(8),
   output_diffs_on_matched_activations:total(7),
   product_diffs:[range(8;13) as $i|total($i)],
   activation_probes:[range(13;29) as $i|total($i)]} end;
{initial:(.[:4]|summary),rounded:(.[4:]|summary)}
