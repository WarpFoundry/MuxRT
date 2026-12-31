# Sorted CUPTI activity. Times below 2^53 ns are exact in awk.
# Attribute overlapping work once to total busy time. Count kernel coverage
# separately, so busy minus kernel coverage is activity without a kernel.
BEGIN { FS="\t" }
NR==FNR {
    if ($4>=9007199254740992 || $4<=0 || $5<=$4 || $6<=0 || $5+$6>=9007199254740992 ||
        (NR>1 && $4<stop[2*NR-2])) bad=1
    for (i=2*NR-1;i<=2*NR;i++) {
        label[i]=$1 "\t" $2 "\t" $3 "\t" (i%2 ? "prefill" : "decode")
        start[i]=(i%2 ? $4 : $5)
        stop[i]=(i%2 ? $5 : $5+$6)
        cursor[i]=kernelEnd[i]=start[i]
    }
    ref[2*NR-1]=$7
    windows=2*NR
    next
}
{
    if (NF<5 || $1<prev || $2<$1) bad=1
    prev=$1
    for(i=1;i<=windows;i++) {
        if ($2<=start[i] || $1>=stop[i]) continue
        a=$1<start[i] ? start[i] : $1
        b=$2>stop[i] ? stop[i] : $2
        if(b>cursor[i]) {
            busy[i]+=b-(a>cursor[i]?a:cursor[i])
            cursor[i]=b
        }
        if(substr($5,1,1)!="@") {
            kernels[i]++
            if(b>kernelEnd[i]) {
                covered[i]+=b-(a>kernelEnd[i]?a:kernelEnd[i])
                kernelEnd[i]=b
            }
        }
        if($5=="@copy" && $4==1) {
            if(a!=$1 || b!=$2) bad=1
            uploads[i]+=$3
            uploadTime[i]+=b-a
        }
        if($5~/W4A16FusedMoeKernel/) fused[i]++
        if($5~/tiered_moe_wait_kernel/) waits[i]+=b-a
        if($5~/A4PackedQuantize|A4PackedPrefillGemm/) bad=1
    }
}
END {
    if(bad || windows!=6) exit 1
    for(i=1;i<=windows;i++) {
        if(!kernels[i] || cursor[i]!=stop[i] || (i%2 && ref[i]!=busy[i]) ||
          (label[i]~/^local-flare/ && fused[i]!=(i%2?79:600))) exit 1
        printf "%s\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n",label[i],stop[i]-start[i],covered[i],busy[i]-covered[i],stop[i]-start[i]-busy[i],uploads[i],uploadTime[i],kernels[i],waits[i]
    }
}
