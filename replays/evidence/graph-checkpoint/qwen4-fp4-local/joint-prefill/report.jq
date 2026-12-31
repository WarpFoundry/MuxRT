def token: type=="number" and .>=0 and .<248320 and floor==.;
$labels[0].rows as $r |
($r|map(first)) as $ids |
$control[0][:384] as $c |
($terminal[0]|map([.id,.fp32])) as $t |
if ($ids|unique|length)!=384 or ($r|length)!=384 or
    ($c!=($r|map([.[0],.[3]]))) or
    any([$c,$mx[0],$route[0],$t,$first[0],$second[0]][];
        map(first)!=$ids or any(.[];length!=2 or (.[1]|token|not))) or
    length!=384 or any(.[];token|not)
then error("unexpected answer set") else
. as $joint |
[range(384) as $i |
    {id:$ids[$i],answer:$r[$i][1],first:$first[0][$i][1],second:$second[0][$i][1],
     control:$c[$i][1],mx:$mx[0][$i][1],route:$route[0][$i][1],terminal:$t[$i][1],joint:$joint[$i]}] |
def both: .first==.answer and .second==.answer;
def scores($k): {
    correct:map(select(.[$k]==.answer))|length,
    first:map(select(.[$k]==.first))|length,
    second:map(select(.[$k]==.second))|length,
    changed:map(select(.[$k]!=.control))|length,
    lost:map(select(.[$k]!=.answer and .control==.answer)|.id),
    gained:map(select(.[$k]==.answer and .control!=.answer)|.id),
    misses:map(select(both and .[$k]!=.answer)|.id)
};
{count:length,reference_both:map(select(both))|length,
 scores:(. as $rows|["control","mx","route","terminal","joint"]|
    map(. as $k|{key:$k,value:($rows|scores($k))})|from_entries),
 common_misses:map(select(.answer as $a|both and ([.control,.mx,.route,.terminal,.joint]|index($a))==null)|.id),
 joint_only_changes:map(select(.control==.mx and .control==.route and .control==.terminal and .control!=.joint)|.id)}
end
