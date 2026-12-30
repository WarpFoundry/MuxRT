# Inputs contain the actual emitted token and strongest five alternatives.
# Use the two local reference passes for diagnostics only.
def valid: type=="number" and .==floor and .>=0 and .<248320;
def rank($key): (map(.token_id)|index($key)) as $r | if $r==null then null else $r+1 end;
$baseline[0].rows as $b |
if length!=384 or ($b|length)!=384 or
   ($b|map(.[0])|unique|length)!=384 or
   map(.id)!=($b|map(.[0])) or map(.id)!=($pass1[0]|map(.[0])) or map(.id)!=($pass2[0]|map(.[0])) or
   map(.token_ids)!=($b|map([.[3]])) or
   any(.[]; .token_ids[0]!=.top[0].token_id or (.top|length)!=5 or
       (.top|map(.token_id)|unique|length)!=5 or
       (.top|map(.logprob) as $p|$p!=($p|sort|reverse)) or
       any(.top[];(.token_id|valid|not) or (.logprob|type!="number" or isfinite==false or .>0)))
then error("panel or ranking mismatch") else
 [range(384) as $i | .[$i] |
   $b[$i][1] as $gold |
   (.top|rank($gold)) as $pos |
   {id,correct:(.token_ids[0]==$gold),rank:$pos,
    gap:(if $pos then .top[0].logprob-.top[$pos-1].logprob else null end),
    first:($pass1[0][$i][1]==$gold),second:($pass2[0][$i][1]==$gold)}] |
 {diagnostic:true,split:$baseline[0].split,unchanged:length,
  correct:(map(select(.correct))|length),
  first_only:(map(select(.first and (.correct|not)))|length),
  second_only:(map(select(.second and (.correct|not)))|length),
  repeated_misses:map(select(.first and .second and (.correct|not))|{id,rank,gap})}
end
