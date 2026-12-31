#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected GB206 CORE directory' >&2;exit 2; }
core=$(realpath -e "$1")
rank=$core/deployments/gb206-tp1-pool/rank-0
d=$(dirname "$(realpath -e "$0")")
root=$(git -C "$d" rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cd "$tmp"
sha256sum "$core/model.safetensors" "$rank/graphs.safetensors" "$rank/kernels.safetensors" |
    sed 's|  .*/|  |' |cmp - "$d/inputs.sha256"
c++ -O2 -std=c++17 -I"$root/src/platform/native/include" "$d/extract.cpp" -l:libzstd.so.1 -o extract
./extract "$core/model.safetensors" "$rank/graphs.safetensors" "$rank/kernels.safetensors" |cmp - "$d/calls.txt"
cmp operands.json "$d/../gb206-replay/graph-operands.json"
sha256sum --check --strict "$d/modules.sha256"
awk '{total+=$2}END{if(NR!=4 || total!=715)exit 1}' "$d/calls.txt"
for id in 67 223 316 439;do
    "${CUOBJDUMP:-cuobjdump}" -elf "$id.cubin" |awk '
        /EIATTR_PARAM_CBANK/ {param=1;next}
        param && /Value:/ {if ($3!="0x1640380") exit 1;bank++;param=0}
        /Ordinal :/ {
            if ($7=="0xa" && $10=="0x88" && $13=="0x10") a++
            if ($7=="0xb" && $10=="0x98" && $13=="0x10") b++
            if ($7=="0xf" && $10=="0xc0" && $13=="0x8") c++
            count++
        }
        END {if (a!=1 || b!=1 || c!=1 || bank!=1 || count!=30)exit 1}'
    "${NVDISASM:-nvdisasm}" -c -ndf "$id.cubin" >image
    awk -v id="$id" -f "$d/bounds.awk" image >>loads
    # Mutate only the temporary text listing. Never edit the module.
    for change in '/IMAD.WIDE.U32/s/0x4,/0x8,/g' 's/ISETP.GE.AND/ISETP.GT.AND/g' \
                  's/0x410]/0x440]/g' 's/0xffffffff, !P/0x0, !P/g';do
        sed "$change" image >bad
        if awk -v id="$id" -f "$d/bounds.awk" bad &>/dev/null;then
            echo "accepted invalid path for $id: $change" >&2;exit 1
        fi
    done
done
cmp loads "$d/loads.txt"
