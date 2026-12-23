#!/usr/bin/env bash
# Publish the exact support matrix shipped with the runtime.
set -euo pipefail
awk '
    /^## Supported models$/ { active=1; sections++ }
    /^## Run a local checkpoint$/ && active { active=0; closed++ }
    active {
        print
        if (/^\| [^ |]+\/[^ |]+ \|/) models++
    }
    END {
        if (sections != 1 || closed != 1 || !models) {
            print "Missing or malformed decoder support matrix" > "/dev/stderr"
            exit 1
        }
    }
' "${1:?unpacked runtime README.md}"
