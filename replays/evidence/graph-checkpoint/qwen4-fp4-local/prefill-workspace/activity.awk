# Sorted CUPTI activity, columns start, end, grid/bytes, block/copy kind, name.
function fail(reason) { print reason >"/dev/stderr"; bad=1;exit 1 }
function reset(){
    busy=kernel=memory=uploads=downloads=jobs=0
    end_all=end_kernel=end_memory=0
    mx=bf=experts=delta=attention=other=0
}
function extra(t0,t1,last){return t1<=last ? 0 : t1-(last>t0 ? last : t0)}
NR==FNR{
    start[++count]=$1
    tokens[count]=$2
    expected[count]=$3
    restores[count]=$4
    if (count>1 && start[count]<=start[count-1]) fail("unordered requests")
    next
}
{
    if (NF!=5 || $1<prior || $2<$1) fail("invalid activity")
    prior=$1
    if ($1<start[1]) next
    if (!idx || (idx<count && $1>=start[idx+1])) {
        if(idx && outputs!=expected[idx]) fail("incomplete readouts")
        ++idx
        outputs=0
        reset()
    }
    if ($5=="@copy" && $3==993280 && $4==2) ++outputs
    if (outputs && !($5=="@copy" && $3==993280 && $4==2 && outputs==1)) next
    busy+=extra($1,$2,end_all)
    if ($2>end_all) end_all=$2
    if ($5=="@set" || $5=="@copy") {
        memory+=extra($1,$2,end_memory)
        if ($2>end_memory) end_memory=$2
        if ($4==1 && $3==1769472) uploads++
        if ($4==2) downloads++
    } else {
        ++jobs
        kernel+=extra($1,$2,end_kernel)
        if ($2>end_kernel) end_kernel=$2
        d=$2-$1
        if ($5~/EncodingE2|mx_activation/) mx+=d
        else if ($5~/EncodingE0/) bf+=d
        else if ($5~/grouped_wave|project_wave|reduce_routes/) experts+=d
        else if ($5~/delta_span|causal_conv/) delta+=d
        else if ($5~/attentionI|rotate_heads/) attention+=d
        else other+=d
    }
    if (outputs==1) {
        if (!jobs || !downloads || uploads<restores[idx]) fail("missing prefill work")
        printf "%d %d %d %d %d %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",idx-1,tokens[idx],jobs,uploads,downloads,end_all-start[idx],kernel,memory,kernel+memory-busy,mx,bf,experts,delta,attention,other
    }
}
END{if (!bad && (idx!=count || outputs!=expected[idx])) fail("incomplete trace")}
