# The first copy is the final prefill readout. Every subsequent interval
# ends with the next full vocabulary readout.
$5=="@copy" && $3==993280 && $4==2 {
    if (n && count!=expected) exit 1
    count=0
    end=$2
    ++n
    next
}
{
    if (!n || n>15 || $1<end || $2<=$1 || $5!~/mx_span.*Li2048/) exit 1
    ++count
    duration+=$2-$1
}
END {
    if (n!=16 || count) exit 1
    print expected, "calls/step,", duration/15e6, "ms/step"
}
