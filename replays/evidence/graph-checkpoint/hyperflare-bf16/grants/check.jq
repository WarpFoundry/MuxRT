($panel[0]|. as $p|[ (.rows[],(.rows|reverse[])) | . as $q |(512,(if (.tokens|length)>256 then 256 else empty end), (if (.tokens|length)>127 then 127 else empty end)) as $cap | {id,cap:$cap,answer:$p.letters[.answer]}]) as $req |
if length!=($req|length) or any(.[];(.ok.token_logprobs|length)!=1) then error("incomplete") else . end |
[to_entries[]|$req[.key]+{t:.value.ok.token_ids[0],p:.value.ok.token_logprobs[0]}] | group_by(.id)|
if any(.[]; group_by(.cap)|any(.[];.[0]!=.[1])) then error("unstable") else . end |
map(unique_by(.cap)|reverse) | . as $a |
[512,256,127] | map(. as $c|[$a[]|.[0] as $orig | (.[]|select(.cap==$c))|{diff:(.t!=$orig.t),score:(.p!=$orig.p),correct:(.answer==.t),lost:(.answer==$orig.t and .answer!=.t)}]|{cap:$c,n:length,changed:map(select(.diff))|length,scores:map(select(.score))|length,correct:map(select(.correct))|length,lost:map(select(.lost))|length})
