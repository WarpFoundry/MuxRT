#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
jq -n '
    def step($phase; $end): {phase:$phase,batch_width:2,resources:{cached_tokens:$end}};
    def answer($i): {token_ids:[$i,2,3],token_logprobs:[-0.25,-0.5,-1]};
    {base:[range(8)|answer(.)],cases:[range(8)|{length:5,cap:3}],
     pairs:[range(16)|{id:tostring,ok:answer(.%8),
            trace:[step("prefill";3),step("prefill";5),step("decode";6),step("decode";7)]}]|reverse}
' >capture
check() {
    jq "$1" capture | jq -e -f "$here/check-fragments.jq"
}
check . | jq -e '.requests==16 and .changed==[]' >/dev/null
check '.pairs[0].ok.token_logprobs[2]=-2' | jq -e '.changed==["15"]' >/dev/null
for mutation in '.pairs[1].id="15"' '.pairs[0].trace[0].resources.cached_tokens=4' \
    '.pairs[3].trace[1].resources.cached_tokens=3' '.pairs[4].trace[2].resources.cached_tokens=7' \
    '.pairs[4].trace[2].phase="prefill"' '.pairs[0].trace[].batch_width=1' \
    '.pairs[3].ok.token_logprobs[0]=null' '.base[0].token_ids[1]=-1' '.cases[6].cap=null'; do
    if check "$mutation" >report 2>error; then exit 1; fi
    grep -Eq 'incomplete two-slot run|invalid fragment output' error
done
