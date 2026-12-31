# Validate ordered route families in a measured request. Input is sorted
# on CUPTI start time. The client has already validated output markers.
function require(ok,msg) {
    if (!ok) {
        print engine,round,n,"output",step,"group",groups,msg >"/dev/stderr"
        failed=1
        exit 1
    }
}
BEGIN {
    mux=(engine=="muxrt")
    require((mux || engine=="local-flare") && (n==16 || n==128 || n==512),"profile")
    require(end<9007199254740992 && start>0 && start<first && first<end,"timestamps")
    step=groups=state=pairs=0
}
$1>=start && $2<=end {
    symbol=$5
    require($1>=prev && $2>=$1,"unsorted or invalid timestamp")
    prev=$1
    require(symbol!~/A4PackedQuantize|A4PackedPrefillGemm|round_wave|grouped_wave|project_wave/,"unexpected route family")
    if (symbol=="@copy" && $4==2 && $3==size) {
        require(step<16 && !state && groups==((mux || step)?40:79),"incomplete route chain")
        require((step==0 && $2<=first) || (step>0 && $1>=first),"prefill boundary")
        step++
        groups=0
        next
    }
    if (symbol!~/tensor_wave|rank_rows|reduce_routes|tiered_moe_gather_kernel|W4A16FusedMoeKernel|W4A16TopKSumKernel/) next
    require(step<16 && (step?$1>=first:$2<=first),"misplaced route")
    if (mux) {
        single=step || groups==39
        width=single || n==16 ? 16 : 224
        expected=single?1:int((n*8+width-1)/width)
        if (symbol~/rank_rows/) {
            require(!state && groups<40,"unpaired ranking")
            state=1
            pairs=0
        } else if (symbol~/tensor_wave/) {
            require((state==1 || state==2) && index(symbol,"tensor_waveILb" (state-1) "ELj" width "E"),"unexpected wave")
            if (state==2) {
                pairs++
                jobs[step?"decode":single?"last":"prompt"]++
                state=1
            } else state=2
        } else {
            require(symbol~/reduce_routesILb1/ && state==1 && pairs==expected,"unpaired reduction")
            require(single?symbol~/RowWeights/:symbol~/BatchWeights/,"wrong gain shape")
            state=0
            groups++
        }
    } else {
        if (!state) require(symbol~/tiered_moe_gather_kernel/,"missing gather")
        if (state==1) require(symbol~/W4A16FusedMoeKernel/,"missing W4A16")
        if (state==2) {
            require(symbol~/W4A16TopKSumKernel/,"missing sum")
            jobs[step?"decode":groups==78?"last":"prompt"]++
            groups++
        }
        state=(state+1)%3
    }
}
END {
    if (failed) exit 1
    require(step==16 && !state && !groups && jobs["last"]==1 && jobs["decode"]==600,"coverage")
    printf "%s\t%d\t%d\t%d\t%d\t%d\n",engine,round,n,jobs["prompt"],jobs["last"],jobs["decode"]
}
