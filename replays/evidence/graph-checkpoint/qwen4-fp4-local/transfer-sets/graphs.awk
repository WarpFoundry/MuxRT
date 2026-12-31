# Activity is sorted by kernel start time. Detect consecutive launches of the
# same graph by the repeated first node, checking coverage before accepting.
function fail(msg){bad=1;print NR,msg >"/dev/stderr";exit 1}
NR==FNR{
    if(NF!=2 || $1<=last || $2<=$1)fail("clock")
    start[++n]=$1;last=end[n]=$2
    next
}
{
    if(NF!=7 || $2<$1 || $6<=0 || $7<=0 || $1<prior)fail("invalid kernel")
    prior=$1
    if($2<start[1] && $5~/tiered_moe_init_kernel/)next
    while(i<n && $1>=start[i+1])i++
    if(!i || $2>end[i])fail("outside request")
    g=$6;node=$7
    if(!step[i] || g!=prev || seen[i,step[i],node]){
        step[i]++
        graph[i,step[i]]=g
    }
    k=step[i]
    prev=g
    seen[i,k,node]=1
    if(!((g,node) in symbol)){symbol[g,node]=$5;size[g]++}
    if(symbol[g,node]!=$5)fail("name")
    calls[i,k]++
    if($5=="_route_topk_triton_kernel")routes[i,k]++
}
END{
    if(bad || n!=96)exit 1
    for(i=1;i<=n;i++){
        aux=0
        printf "["
        for(j=1;j<=step[i];j++){
            g=graph[i,j]
            if(size[g]!=calls[i,j])fail("coverage")
            if(size[g]==16){aux++;continue}
            if(routes[i,j]!=40)fail("routing")
            printf "%s[%d,%d]",(j-aux>1?",":""),g,size[g]
        }
        if(aux!=1 || step[i]<=1)fail("schedule")
        print "]"
    }
}
