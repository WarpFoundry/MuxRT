#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
awk '
NF != 9 { exit 1 }
{ for (i=1;i<=9;i++) if ($i !~ /^[0-9]+$/) exit 1 }
$1 != (NR<=4 ? 128 : 256) || $2 != int((NR-1)%4/2) || $3 != (NR-1)%2 { exit 1 }
$4 > 16 || $5 > $4*8*$1 || $6+$7+$8+$9 != 0 { exit 1 }
$1==256 && $3==1 { if (!$4 || $5<2*$4) exit 1; next }
$4 || $5 { exit 1 }
END { if (NR!=8) exit 1 }
' "${1:-results.txt}"
