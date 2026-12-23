#!/usr/bin/env bash
# Single and multiple sessions share one resident allocation and one workspace.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$work"
mkdir package
cat >resolve <<'SH'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == resolve ]]
jq -e 'if .memory_limits_mib and .memory_limits_mib.gpu!=(env.EXPECTED_NUMERIC|tonumber) then
    error("unexpected memory limit") else
    {plans:[{compute:["device"],options:{}}],compute_devices:{device:{pool_domain:"gpu"}}}
    end' "$2"
SH
chmod +x resolve
for count in 1 2 4 0 -1 1.5 null '"2"'; do
    echo '{}' >deploy.json
    jq -n --argjson n "$count" '
        {targets:{cuda:{max_sessions:$n,resident_mib:{"$device":1903},
                        session_mib:{"$device":35},work_mib:{"$device":16}}}}' >package/muxrt_model.json
    case "$count" in
        1|2|4)
            export EXPECTED_NUMERIC=$((1903+35*count+16))
            actual=$(bash "$here/base-budget.sh" "$work/resolve" .)
            [[ $actual == "$EXPECTED_NUMERIC" ]]
            [[ $(jq .memory_limits_mib.gpu deploy.json) == "$actual" ]]
            ;;
        *)
            if bash "$here/base-budget.sh" "$work/resolve" . 2>error; then exit 1; fi
            grep -q 'invalid session count' error
            [[ $(cat deploy.json) == '{}' ]]
            ;;
    esac
done
