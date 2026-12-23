# Sourced by run-paired.sh. The local launcher must exec the peer in place.
# Never signal a PID discovered via the network or supplied by the caller.
owned_peer=
stop_peer() {
    if [[ -n $owned_peer ]]; then
        kill "$owned_peer" 2>/dev/null || :
        wait "$owned_peer" || :
        owned_peer=
    fi
}
peer_identity() {
    local pid=$1
    ss -Hlnpt "sport = :$port" | awk -v pid="$pid" '
      $4=="127.0.0.1:" port && index($0,"pid=" pid ",") {owned++}
      END {exit !(NR==1 && owned==1)}' port="$port"
    sha256sum <"/proc/$pid/exe" | sed 's/  -$/  peer/'
    sha256sum <"/proc/$pid/cmdline" | sed 's/  -$/  arguments/'
    jq -ceRs -f "$here/capacity.jq" <"/proc/$pid/cmdline"
}
start_peer() {
    local sockets i
    sockets=$(ss -Hlnt "sport = :$port")
    [[ -z $sockets ]] || { echo 'peer port already occupied' >&2; return 2; }
    "$launcher" >"$work/peer.log" 2>&1 &
    owned_peer=$!
    for ((i=0; i<180; ++i)); do
        kill -0 "$owned_peer" 2>/dev/null || { echo 'peer exited before startup' >&2; return 2; }
        if curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$port/v1/models" >/dev/null; then
            peer_identity "$owned_peer" >"$dir/peer.identity"
            if [[ $graph == onnx ]]; then cmp "$out/pt2/peer.identity" "$dir/peer.identity"; fi
            return 0
        fi
        sleep 1
    done
    echo 'peer startup timeout' >&2
    return 2
}

# Match the pinned independent binary and the core audited by the caller.
verify_reference() {
    local ref=$1 core=$2
    grep '  flare$' "$ref/versions.sha256" | sed 's/  flare$/  peer/' | cmp - <(head -1 "$dir/peer.identity")
    # Verify the running process uses the checked core, not just the same binary.
    jq -eRs --arg core "$core" '
        split("\u0000") as $a | $a[1]=="run" and $a[2]==$core and
        ($a|index("--verify-weights")!=null and index("--no-scheduler-cost-cache")!=null)
    ' <"/proc/$owned_peer/cmdline" >/dev/null
}
