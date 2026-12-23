def check($ok; $why): if $ok then . else error($why) end;
def nat: type=="number" and isfinite and .>=0 and .==floor;
def score: type=="number" and isfinite and .<=0;
def prediction: (.local|nat) and (.peer|nat) and (.local_logprob|score) and (.peer_logprob|score);
def passes: ., (if has("reverse") then .reverse else empty end);
def retained($gold): any(passes; .peer==$gold);
check(length==$files; "missing or extra record") | .[0] as $panel | .[1] as $source | .[2:] as $runs
| $panel.rows as $rows
| check(($rows|length)==384 and ($rows|map(.id)|unique|length)==384
        and ($panel.tokenizer|test("^[0-9a-f]{64}$")) and ($runs|length)>=2; "invalid panel or run count")
| check($source.panel_sha256==$hash and ($source.samples|length)==384; "source panel mismatch")
| check(all($runs[]; .mode=="quality" and .panel_sha256==$hash and
        .text_tokenizer_sha256==$panel.tokenizer and (.samples|length)==384 and
        (.peer|test("^[1-9][0-9]{0,4}$")) and (.peer|tonumber)<=65535 and .greedy_verified==true and
        (all(.samples[];has("reverse")) or all(.samples[];has("reverse")|not)) and
        (.clamps_before|type=="array" and length==3 and all(.[];nat)) and
        .clamps_before==.clamps_after); "unverified capture")
| [range(384) as $i | $rows[$i] as $q | $source.samples[$i] as $s
   | $panel.letters[$q.answer] as $gold | [$runs[].samples[$i]] as $r
   | check(($q.id|nat) and ($gold|nat) and $q.id==$s.id and ($s.token|nat) and
        all($r[]; .id==$q.id and .answer==$gold and all(passes;prediction)); "misaligned samples")
   | {id:$q.id, correct:($r[0]|all(passes;.local==$gold)),
      peers:[$r[]|retained($gold)], source_correct:($s.token==$gold),
      archived_only:($s.token!=$gold and ($r[0]|retained($gold)|not) and any($r[1:][];retained($gold))),
      required:($s.token==$gold or any($r[];retained($gold))),
      peer_changed:($r|map(passes|.peer)|unique|length>1),
      score_changed:($r|map(passes|.peer_logprob)|unique|length>1),
      local_changed:($r|map(passes|.local)|unique|length>1)}]
| if $ARGS.named.profile then
    . as $rows |
    def ids: map(.id)|sort;
    def losses: map(select(.correct|not))|ids;
    def group: {required:length, lost:losses};
    {panel_sha256:$hash, captures:($runs|length),
     overall:map(select(.required))|group,
     always:map(select(.peers|all))|group,
     intermittent:map(select((.peers|any) and (.peers|all|not)))|group,
     source_only:map(select(.source_correct and (.peers|any|not)))|group,
     peer_misses:[range($runs|length) as $i |
        $rows|map(select(.required and (.peers[$i]|not)))|ids] |
        group_by(.)|map({captures:length, lost:.[0]})}
  elif $archive then
    {panel_sha256:$hash, prior_captures:($runs|length)-1,
     historical_only:map(select(.archived_only)|.id)|sort,
     required:map(select(.required))|length, lost:map(select(.required and (.correct|not))|.id)|sort}
  else .
| {panel_sha256:$hash, captures:($runs|length), correct:map(select(.correct))|length,
   peer_correct:[$runs[].samples|map(select(retained(.answer)))|length],
   required:map(select(.required))|length, lost:map(select(.required and (.correct|not))|.id),
   unstable_peer:map(select(.peer_changed)|.id), unstable_local:map(select(.local_changed)|.id),
   peer_score_changes:map(select(.score_changed))|length}
  end
