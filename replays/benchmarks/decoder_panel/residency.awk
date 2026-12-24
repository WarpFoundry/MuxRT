BEGIN { FS=", " }
$1==peer || (index($2,cache)==1 && $2~/\/worker$/) {
    if ($1!~/^[0-9]+$/ || $3!~/^[0-9]+$/) invalid=1
    if ($1==peer) {
        p++
        if ($3+0>highp) highp=$3+0
    } else {
        if (w && worker!=$1) invalid=1
        worker=$1
        w++
        if ($3+0>highw) highw=$3+0
    }
}
END {
    if (invalid || highw<=0 || (!worker_only && highp<=0)) {
        print "invalid or ambiguous GPU samples" >"/dev/stderr"
        exit 2
    }
    if (worker_only) {
        printf "{\"interval_ms\":10,\"worker_mib\":%d,\"worker_samples\":%d}\n",highw,w
        exit
    }
    printf "{\"interval_ms\":10,\"worker_mib\":%d,\"peer_mib\":%d,\"worker_samples\":%d,\"peer_samples\":%d}\n",highw,highp,w,p
}
