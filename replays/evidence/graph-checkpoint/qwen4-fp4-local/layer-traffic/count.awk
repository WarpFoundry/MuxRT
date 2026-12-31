# First input is request start/end. Second is the sorted submission and route timeline.
function fail(s) {bad=1;print NR,s >"/dev/stderr";exit 1}
NR==FNR{
    if(NF!=2 || $1<=last || $2<=$1)fail("clock")
    start[++n]=$1;last=end[n]=$2
    next
}
{
    if($1<prior)fail("timeline")
    prior=$1
    if($1<start[1])next
    while(i<n && $1>=start[i+1])i++
    if($1>end[i])fail("outside request")
    if($2=="route"){if(++layers[i]>40)fail("route count");next}
    if($2=="gather"){
        if(!layers[i] || ++gathers[i,layers[i]]>2)fail("unexpected gather")
        next
    }
    if(gathers[i,layers[i]]>=(layers[i]==40?1:2))fail("late upload")
    if($2!="copy" || $3<=0 || $3%1769472 || !layers[i])fail("size")
    copies[i,layers[i]]+=$3/1769472
}
END{
    if(bad || n!=96)exit 1
    for(i=1;i<=n;i++){
        if(layers[i]!=40)fail("missing layer")
        for(j=1;j<=40;j++){
            if(gathers[i,j]!=(j==40?1:2))fail("missing gather")
            v=copies[i,j]
            if(v<1 || v>(j==40?8:256))fail("range")
            printf "%d%s",v,(j==40?"\n":" ")
        }
    }
}
