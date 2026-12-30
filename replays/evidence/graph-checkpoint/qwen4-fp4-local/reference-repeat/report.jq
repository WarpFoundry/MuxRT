def token: type=="string" and test("^token_id:(0|[1-9][0-9]{0,5})$") and (split(":")[1]|tonumber)<248320;
def score: type=="number" and isfinite and .<=0;
def winners: .top|map(.) as $scores|to_entries|map(select(.value==($scores|max))|.key)|sort;
(if $schedule=="cycle" then [range(12)|393,212,220,355,602,670,379]
 elif $schedule=="blocks" or ($schedule=="legacy" and $profile=="signed") then [(range(12)|393),(range(12)|212)]
 else error("unknown schedule") end) as $ids |
if map(.id)!=$ids or ($profile!="signed" and $profile!="development") or
   any(.[]; (.cache==0 and
    (if $schedule=="legacy" then (has("drafts") or has("ms")|not)
     else .drafts==0 and (.ms|type=="number" and isfinite and .>0) end)
    and (.pred|token) and (.score|score) and (.top|type=="object" and length==5 and
      (to_entries|all(.[];(.key|token) and (.value|score))))
    and (. as $r|(.top|has($r.pred)|not) or .top[.pred]==.score)
    and ($profile=="signed" or (.top[.pred]==.score and (.top|map(.)|max)==.score)))|not)
then error("invalid schedule or result") else
 {profile:$profile,schedule:$schedule,requests:length,
  results:group_by(.id)|map({id:.[0].id,vectors:(map(.top)|unique|length),
    emitted:(map(.pred)|unique),tied:([.[]|winners|select(length>1)]|length),
    unique_winners:([.[]|winners|select(length==1)[]]|unique),
    winner_sets:(map(winners)|unique)})}
end
