def mid: sort | (length/2|floor) as $i | (.[$i]+.[$i-1])/2000000;
if length!=140 then error("missing pair") else . end |
[range(70) as $i | .[2*$i:2*$i+2] |
 if any(.[];(.arrival_ns|length)!=1 or .arrival_ns[0]<=0 or (.ids|length)!=1 or (.token_logprobs|length)!=1) or (map([.ids,.token_logprobs])|unique|length)!=1 then error("mismatch") else . end |
 select($i%10>=2) | map(.arrival_ns[0]) | {slice:.[ $i%2 ],full:.[1-$i%2]}] |
def report: {pairs:length,full:map(.full)|mid,slice:map(.slice)|mid,delta:map(.slice-.full)|mid,faster:map(select(.slice<.full))|length};
report + {rounds:[range(7)as $r|.[8*$r:8*$r+8]|report|.delta]}
