# Match each request to a single complete prefill graph and one sampler.
# Sort order of activity records is unspecified.
function fail() { bad=1; exit 1 }
NR==FNR {
    if (NF!=2 || $1<=last || $2<=$1) fail()
    start[++n]=$1
    last=end[n]=$2
    next
}
{
    if (NF!=7 || $2<$1 || $6!~/^[1-9][0-9]*$/ || $7!~/^[1-9][0-9]*$/) fail()
    if ($2<start[1] && $5~/tiered_moe_init_kernel/) next
    l=1; r=n
    while (l<r) {
        mid=int((l+r)/2)
        if ($1>end[mid]) l=mid+1
        else r=mid
    }
    if ($1<start[l] || $2>end[l] || seen[l,$6,$7]++) fail()
    key=$6 SUBSEP $7
    if (!(key in names)) {names[key]=$5; nodes[$6]++}
    if (names[key]!=$5) fail()
    calls[l,$6]++
    ids[l,$6]=1
    if ($5=="_pack_topk_routes_sorted_kernel") sorted[l]++
    if ($5=="_pack_topk_routes_sort_kernel") scatter[l]++
    if ($5=="_short_conv_tiled_kernel") tiled[l]++
}
END {
    if (bad || n!=96) exit 1
    for (i=1;i<=n;i++) {
        main=0; small=0
        for (g in nodes) {
            if (!((i,g) in ids)) continue
            if (calls[i,g]!=nodes[g]) exit 1
            if (nodes[g]==16) small++
            else {
                if(main) exit 1
                main=g
            }
        }
        if (!main || small!=1) exit 1
        printf "{\"graph\":%d,\"nodes\":%d,\"sorted\":%d,\"scatter\":%d,\"tiled\":%d}\n",main,nodes[main],sorted[i],scatter[i],tiled[i]
    }
}
