#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash requests.sh | sha256sum | cmp - requests.sha256
for name in control trial trial2 control2; do
    cmp "$name.sha" control.sha
    awk '/ at /{print $4}' "$name.log" | jq -esc --arg run "$name" '
      if length!=62 or any(.[]; type!="number" or .<=0) then error("missing timing") else
      .[6:30] as $s |
      {run:$run,median_ms:[range(3) as $k |
         [range($k;24;3) as $i|$s[$i]]|sort|(.[3]+.[4])/2]} end'
done
