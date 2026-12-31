#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash report.sh |cmp - report.json
awk 'NR==FNR{
        if(NF!=7 || $1!=128*2^(FNR-1) || $2!=38 || $3!=8192*$1 || $7>=$6 || $7>=$5)exit 1
        words[FNR]=$3; original[FNR]=$4; next
    }
    {i=(FNR-1)%3+1
     if(NF!=3 || $1!=128*2^(i-1) || $2!=words[i] || $3<0 || $3>$2)exit 1
     if(FNR<=3 && $3!=original[i])exit 1
     if(FNR>3 && $3>=original[i])exit 1
     errors[int((FNR-1)/3)]+=$3}
    END{if(NR!=9 || FNR!=6 || errors[0]!=3129136 || errors[1]!=142)exit 1}
' formulas.txt native.txt
