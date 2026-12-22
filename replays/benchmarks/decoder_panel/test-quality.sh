#!/bin/bash
set -euo pipefail
base=replays/evidence/graph-checkpoint/native-hybrid/quality.json
compare() { jq -es -f "$(dirname "$0")/quality-regression.jq" "$base" -; }
compare <"$base"
for edit in '
  ([.answers[]|select(.correct)][0].id) as $id |
  ([.answers[]|select(.correct|not)][0].id) as $other |
  (.answers[]|select(.id==$id or .id==$other).correct) |= not
' '.answers[1].id=.answers[0].id' '.answers|=reverse' '.panel_sha256=.source_sha256' '.correct+=1'; do
    if jq "$edit" "$base" | compare 2>/dev/null; then
        echo "Accepted a regression or a mismatched report" >&2
        exit 1
    fi
done

# A stable choice can hide a changed score across request orders.
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
touch "$work/tokenizer.json"
jq -n --arg sha "$(sha256sum <"$work/tokenizer.json" | cut -d' ' -f1)" '
    {tokenizer:$sha,letters:{A:32,B:33},rows:[{id:7,tokens:[3],answer:"A",choices:2}]}
' >"$work/panel"
cat >"$work/host" <<'STUB'
#!/bin/bash
set -eu
if [[ $1 == import ]]; then
    mkdir -p "$3/package"
    echo '{"model":"test"}' >"$3/package/muxrt_model.json"
    exit
fi
jq -cs --argjson replies "$REPLIES" '
    if length!=2 or any(.[];.input.return_logprobs!=true or .input.temperature!=0 or .input.top_k!=1)
    then error("missing greedy settings") else $replies[]|{ok:{token_ids:[32],token_logprobs:.}} end'
STUB
chmod +x "$work/host"
run_scored() {
    REPLIES=$1 bash "$(dirname "$0")/quality.sh" --scores "$work/host" "$work" "$work/panel"
}
run_scored '[[-1],[-1]]' | jq -e '.correct==1 and .answers[0].logprob == -1'
for bad in '[[-1],[-2]]' '[[0.1],[0.1]]' '[[],[]]' '[[null],[null]]'; do
    if run_scored "$bad" 2>/dev/null; then exit 1; fi
done
jq '.answers[].logprob=-1' "$base" | compare
for edit in '.answers[0].logprob=-1' '.answers[].logprob=0.125' '.answers[].logprob=null'; do
    if jq "$edit" "$base" | compare 2>/dev/null; then exit 1; fi
done
