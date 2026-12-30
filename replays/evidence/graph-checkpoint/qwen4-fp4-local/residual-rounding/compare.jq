# Diagnostic comparison on one frozen source of truth. Every run is an
# ordered array of [question ID, emitted token ID] pairs.
def token: type=="number" and floor==. and .>=0 and .<248320;
def pairs($ids):
  type=="array" and length==1 and (.[0]|type=="array" and length==384 and
    map(.[0])==$ids and all(.[];type=="array" and length==2 and (.[1]|token)));
def ids(f): map(select(f)|.id);
def compare(f):
  ids(f and (.base|not)) as $before |
  ids(f and (.trial|not)) as $after |
  {questions:(ids(f)|length),base_misses:$before,trial_misses:$after,
   recovered:($before-$after),new_losses:($after-$before)};
.rows as $truth | ($truth|map(.[0])) as $ids |
if .columns!=["id","expected","a4","a16"] or .split!=$split or
   ($truth|type!="array" or length!=384) or ($ids|unique|length)!=384 or
   any($truth[];type!="array" or length!=4 or any(.[];token|not)) or
   any([$first,$second,$base,$trial][];pairs($ids)|not) or
   ($base[0]|map(.[1]))!=($truth|map(.[3]))
then error("invalid frozen panel, control or response order") else
[range(384) as $i | $truth[$i][1] as $answer |
  $first[0][$i][1] as $a | $second[0][$i][1] as $b |
  $base[0][$i][1] as $old | $trial[0][$i][1] as $new |
  {id:$ids[$i],first:($a==$answer),second:($b==$answer),
   base:($old==$answer),trial:($new==$answer),changed:($old!=$new),
   stable:($a==$b),old_match:($old==$a),new_match:($new==$a)}] |
{diagnostic:true,split:$split,questions:length,
 base_correct:(ids(.base)|length),trial_correct:(ids(.trial)|length),
 changed_ids:(ids(.changed)|length),lost:ids(.base and (.trial|not)),
 gained:ids(.trial and (.base|not)),changed_wrong:ids(.changed and (.trial or .base|not)),
 first:compare(.first),second:compare(.second),
 both:compare(.first and .second),either:compare(.first or .second),
 stable_reference:{questions:(ids(.stable)|length),
   base_agreement:(ids(.stable and .old_match)|length),
   trial_agreement:(ids(.stable and .new_match)|length)}}
end
