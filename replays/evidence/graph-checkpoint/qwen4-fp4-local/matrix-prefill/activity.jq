def med:sort|length as $n|(.[($n/2|floor)]+.[(($n-1)/2|floor)])/2;
def summary:
 {requests:length,launches:map(.[2])|med,
  first:map(.[5])|med,kernels:map(.[6])|med,memory:map(.[7])|med,
  overlap:map(.[8])|med,exposed_memory:map(.[7]-.[8])|med,
  idle:map(.[5]-.[6]-.[7]+.[8])|med,
  mx:map(.[9])|med,bf:map(.[10])|med,routed:map(.[11])|med,
  delta:map(.[12])|med,attention:map(.[13])|med,other:map(.[14])|med};
if length!=45 or any(to_entries[]; .key as $i | .value |
 length!=15 or .[0]!=$i or .[1]!=[16,128,512][$i%3] or .[4]<1 or
 any(.[]; type!="number" or .<0 or floor!=.) or .[8]>.[6] or .[8]>.[7] or
 .[6]+.[7]-.[8]>.[5] or (.[9:]|add)<.[6] or .[9]*.[10]*.[11]==0)
then error("invalid trace") else . end |
map(.[0:5]+(.[5:]|map(./1e6))) as $all |
[range(3) as $k |[$all[range(6+$k;45;9)]]|summary]
