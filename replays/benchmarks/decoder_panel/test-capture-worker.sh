#!/usr/bin/env bash
# Exercise the real capture driver and stream contract without CUDA.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
mkdir checkpoint
printf '{}' >checkpoint/config.json
printf '{}' >checkpoint/tokenizer.json
printf 'fixture' >checkpoint/model.safetensors
(cd checkpoint && sha256sum config.json tokenizer.json model.safetensors) >manifest
jq -cn --arg tokenizer "$(sha256sum <checkpoint/tokenizer.json|cut -d' ' -f1)" \
    '{tokenizer:$tokenizer,rows:[{id:7,tokens:[13]},{id:3,tokens:[4]}]}' >panel
cat >host <<'SH'
#!/usr/bin/env bash
set -euo pipefail
if [[ $1 == import ]]; then
    mkdir -p "$3/package"
    echo '{"model":"test"}' >"$3/package/muxrt_model.json"
    ln -s "$PWD/stock" "$3/package/worker"
    exit
fi
[[ $1 == stream && $3 == --reuse ]]
cmp candidate "$(dirname "$2")/package/worker"
jq -ecs '
    if map(.id)!=["0","1","2","3"] or map(.input.input_ids[0])!=[13,4,4,13] or
       any(.[]; .input|has("answer") or .top_k!=1 or .max_new_tokens!=1 or .temperature!=0)
    then error("request mismatch") else
    to_entries[] | {ok:{token_ids:[.value.input.input_ids[0]],token_logprobs:[(-.key)]}}
    end' | case ${FAULT:-} in
        missing) sed '1d';;
        invalid) jq -c '.ok.token_logprobs=[null]';;
        *) cat;;
    esac
SH
echo stock >stock
echo candidate >candidate
chmod +x host candidate
run() { bash "$here/capture-worker.sh" host candidate checkpoint manifest panel "$1"; }
reject() {
    if run "$1" >/dev/null 2>/dev/null;then echo "accepted $1" >&2; exit 1; fi
    [[ ! -e $1 ]]
}
run report
grep -qx stock stock
jq -e '(.rows|map(.id)==[7,3] and map(.token)==[13,4] and
    map(.reverse)==[13,4] and map(.reverse_score)==[-3,-2])' report >/dev/null
if run report;then exit 1;fi
FAULT=missing reject short
FAULT=invalid reject null
echo changed >checkpoint/model.safetensors
reject mismatch
