# Sorted by monotonic submission or GPU activity time.
function fail(reason){bad=1;print NR,reason >"/dev/stderr";exit 1}
NR==FNR {
    if(NF!=2 || $1<=last || $2<=$1)fail("invalid request")
    start[++n]=$1;last=end[n]=$2
    next
}
{
    if($1<prior)fail("order")
    prior=$1
    if($1<start[1])next
    while(i<n && $1>=start[i+1])i++
    if($1>end[i])fail("outside request")
    if($2=="route"){
        l=++layers[i];stage=(l-1)%40+1
        if(l>160)fail("layer")
        for(d=1;d<=128;d++)if(owner[d]==stage)stale[i,l]++
        next
    }
    if($2=="gather"){
        if(!layers[i] || ++gathers[i,l]>2)fail("gather")
        next
    }
    if(gathers[i,l]>=(stage==40?1:2))fail("late")
    if(!layers[i] || $2!="copy" || NF!=4 || $3<1 || $4<1)fail("submission")
    s=$3;d=$4
    if(d<1 || d>128 || s>10240)fail("slot")
    if(!(d in touched)){touched[d]=1;maxd++}
    if((s in layer) && layer[s]!=stage)fail("shared source")
    if(!(s in layer)){layer[s]=stage;ordinal[s]=++unique[stage]}
    if(++seen[i,l,s]>1)fail("duplicate source")
    owner[d]=stage
    total[i,l]++
    k=ordinal[s]-1
    mask[i,l,int(k/4)]+=2^(k%4)
}
END{
    if(bad||n!=96)exit 1
    if(maxd!=128)fail("device pool")
    for(i=1;i<=n;i++){
        if(layers[i]==0 || layers[i]%40)fail("missing layer")
        for(j=1;j<=layers[i];j++){
            if(gathers[i,j]!=(j%40==0?1:2))fail("missing gather")
            if(unique[(j-1)%40+1]>256 || !total[i,j] || total[i,j]>(j%40==0?8:256))fail("size")
            printf "%d %d %d %d ",i,j,total[i,j],stale[i,j]+0
            for(k=0;k<64;k++)printf "%x",mask[i,j,k]
            printf "\n"
        }
    }
}
