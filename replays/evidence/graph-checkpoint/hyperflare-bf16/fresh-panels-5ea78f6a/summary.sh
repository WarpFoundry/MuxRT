#!/usr/bin/env bash
# Generate the bilingual README comparison from the same holdout recordings.
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
export LC_ALL=C
quality=$(bash quality.sh)
bash timing.sh holdout | awk -F ' [|] ' -v quality="$quality" '
BEGIN {
    if (split(quality,rows,"\n")!=6) exit 2
}
NR%4==1 {
    split(rows[2*(++n)-1],q)
    if ($1!=q[1] || q[5]!~/^[0-9]+$/ || q[6]!~/^[0-9]+$/) exit 2
    printf "%s | %s / %s | %s | %s / %s | %s | %.1f%% / %.1f%% |\n", \
        $1,$2,$3,$7,$4,$5,$6,100*q[5]/384,100*q[6]/384
}
END { if(n!=3) exit 2 }'
