#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
mkdir package
echo '{"model":"example"}' >package/muxrt_model.json
jq -cn '{rows:[range(384)|{id:.,tokens:[range(128)]}]}' >panel
cat >host <<'SH'
#!/bin/sh
# The driver isolates PATH to the host directory.
exec "$(dirname "$0")/jq" -c '
    .input.max_new_tokens as $k | .input.prefill_chunk as $cap |
    {ok:{token_ids:[range($k)],token_logprobs:[range($k)| -1]},
     trace:([range($cap;128;$cap),128|{phase:"prefill",resources:{cached_tokens:.}}]+
            [range(1;$k)|{phase:"decode",resources:{cached_tokens:(128+.)}}])}'
SH
chmod +x host
ln -s "$(command -v jq)" jq
ln -s "$(command -v dirname)" dirname
bash "$here/check-panel-windows.sh" "$work/host" . panel >single
bash "$here/check-panel-windows.sh" "$work/host" . panel 3 capture.gz >multi
cmp single multi
jq -e '.requests==1152 and .changed==[] and [.limits[].split]==[384,0,0]' multi >/dev/null
gzip -dc capture.gz >raw
check() {
    jq -s ". | $1 | .[]" raw | jq -es --argjson count 3 --slurpfile panel panel -f "$here/panel-windows.jq"
}
check '.[2].ok.token_logprobs[2]=-2' | jq -e '.changed==[{id:0,cap:127}]' >/dev/null
for corrupt in '.[2].ok.token_ids[2]=-1' '.[0].ok.token_logprobs[1]=null' \
    '.[2].trace[0].resources.cached_tokens=128' '.[1].trace[-1].resources.cached_tokens=129' \
    '.[0].trace|=reverse' 'del(.[0])'; do
    if check "$corrupt" >/dev/null 2>&1; then echo "accepted $corrupt" >&2;exit 1;fi
done
