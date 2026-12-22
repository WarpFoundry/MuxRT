#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
gzip -dc trace.gz | jq -Rn '
    [inputs|split(" ")] |
    if (unique_by(.[1])|length)!=length or any(.[];.[0]!="18" or
        (.[2:]!=["2","16x48x1"] and .[2:]!=["8","8x48x1"]))
    then error("bad launch trace") else map(.[2]) end' >"$work/graphs"
gzip -dc original.json.gz sorted.json.gz | jq -es --slurpfile graphs "$work/graphs" '
    def keys_of_rows: map([.id,.length]);
    .[0][:384] as $base | ($base|sort_by(.length)) as $ordered |
    if length!=2 or ($base|unique_by(.id)|length)!=384 or
       (add|keys_of_rows)!=(($base+($base|reverse)+$ordered+($ordered|reverse))|keys_of_rows)
    then error("incomplete or misordered capture") else add end |
    reduce .[] as $row ({i:0,rows:[]};
       if ($row.prefill_launches!=1 and $row.prefill_launches!=2) then error("invalid launch count") else
       .rows+=[($row+{graphs:($graphs[0][.i:.i+$row.prefill_launches]|join(","))})] | .i+=$row.prefill_launches end) |
    if .i!=($graphs[0]|length) then error("unmatched launches") else .rows end |
    def changes(field): map(field)|unique|length>1;
    {requests:length, launches:($graphs[0]|length),
     changed_ids:group_by(.id)|map(select(changes(.token))|.[0].id),
     changed_scores:group_by(.id)|map(select(changes(.logprob))|.[0].id),
     changed_graphs:group_by(.id)|map(select(changes(.graphs))|.[0].id),
     changed_scores_same_graphs:group_by([.id,.graphs])|map(select(changes(.logprob))|.[0].id)}
'
for kind in fused scalar strict nodes; do
    gzip -dc "$kind.json.gz" | jq -e --arg key "$kind" --slurpfile plans plans.json \
        --slurpfile ref ../history/paired/pt2/quality.json \
        --slurpfile old ../bundle-check/trial/paired/pt2/quality.json \
        --slurpfile src ../graphs/reloaded.json '
        $plans[0].retention as $r | . as $result |
        if .panel_sha256!=$r.panel_sha256 or .orders!=["forward","reverse"] then error("invalid replay") else
        [.answers,$ref[0].samples,$old[0].samples,$src[0].samples]|transpose|
        map(. as [$a,$n,$b,$s] |
            if $a.id!=$n.id or $a.id!=$b.id or $a.id!=$s.id then error("id mismatch") else
            {id:$a.id, correct:($a.token==$n.answer), needed:([$n.peer,$b.peer,$s.token]|index($n.answer)!=null)} end) |
        length==384 and (map(select(.needed))|length)==$r.required and
        (map(select(.correct))|length)==$r.candidates[$key].correct and
        (map(select(.needed and (.correct|not))|.id)|sort)==$r.candidates[$key].lost end' >/dev/null
done
