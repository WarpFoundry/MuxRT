# Validate the recorded one-token observations, including tied maxima.
def valid_id: type=="string" and test("^token_id:(0|[1-9][0-9]*)$") and
  (ltrimstr("token_id:")|tonumber)<248320;
def valid:
  .cache==0 and (.pred|valid_id) and (.score|type=="number") and
  (.top|type=="object" and length==5 and all(keys[];valid_id)
    and all(.[];type=="number" and .<=0)) and
  .top[.pred]==.score and (.top|map(.)|max)==.score;
if .panel_sha256!="1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775"
  or (.runs|map(.id))!=[393,212]
  or any(.runs[]; .observations|type!="array" or length!=12 or any(.[];valid|not))
then error("invalid fixed-panel observations") else
  [.runs[] | .id as $id | .observations |
    {id:$id,answers:(group_by(.pred)|map({key:.[0].pred,value:length})|from_entries),
     distinct_scores:(map(.score)|unique|length),
     tied:(map(select(.score as $s|[.top[]|select(.==$s)]|length>1))|length)}] |
  {questions:.,repeatable_ids:all(.[];.answers|length==1)}
end
