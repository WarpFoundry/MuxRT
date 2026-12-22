# Diagnostic only. Compare both arms within each pass, then each arm across passes.
def check($ok): if $ok then . else error("invalid crossover capture") end;
def nat: type=="number" and isfinite and floor==. and .>=0;
def score: type=="number" and isfinite and .<=0;
. as [$p,$r] | ($p.rows|length) as $n
| check(length==2 and $n>0 and ($p.rows|map(.id)|unique|length)==$n and
    $r.mode=="cross" and $r.greedy_verified==true and $r.panel_sha256==$hash and
    $r.text_tokenizer_sha256==$p.tokenizer and ($p.tokenizer|test("^[0-9a-f]{64}$")) and
    ($r.peer|test("^[1-9][0-9]{0,4}$") and tonumber<=65535) and
    $r.clamps_before==$r.clamps_after and ($r.clamps_before|type=="array" and length==3 and all(.[];nat)) and
    ($r.samples|type=="array" and length==4*$n))
| [range($n) as $i | $p.rows[$i] as $q |
    [range(2) as $pass | [range(2) as $arm |
      (($i+$arm+$pass)%2) as $turn |
      $r.samples[2*(if $pass==0 then $i else 2*$n-1-$i end)+$turn]
      | check(.arm==$arm and .reverse==($pass==1) and .local_first==($turn==0)
          and (.id|nat) and .id==$q.id and .answer==$p.letters[$q.answer] and (.answer|nat)
          and (.local|nat) and (.peer|nat) and (.local_logprob|score) and (.peer_logprob|score)
          and (.peer_tie|type=="boolean"))]]]
| def changes($field):
    {forward:map(select(.[0][0][$field]!=.[0][1][$field])|.[0][0].id),
     reverse:map(select(.[1][0][$field]!=.[1][1][$field])|.[0][0].id),
     first_arm:map(select(.[0][0][$field]!=.[1][0][$field])|.[0][0].id),
     second_arm:map(select(.[0][1][$field]!=.[1][1][$field])|.[0][1].id)};
  {questions:$n, local:changes("local"),peer:changes("peer"),
   local_score:changes("local_logprob"),peer_score:changes("peer_logprob"),
   peer_tie:changes("peer_tie"),
   lost:map(select(all(.[][]; .local!=.answer) and any(.[][]; .peer==.answer))|.[0][0].id)}
