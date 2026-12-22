# Single GPU, single worker. MODE=pool reads CUPTI device allocation activity.
# MODE=vmm tracks physical handles through the last virtual mapping.
function fail(why) { print why >"/dev/stderr"; error=1; exit 2 }
function change(n) {
    live+=n
    if(live<0) fail("release before allocation")
    if(live>peak) peak=live
}
function drop(id) {
    if(--refs[id]==0) { change(-size[id]); delete size[id] }
}
BEGIN { if(MODE!="pool" && MODE!="vmm") fail("expected MODE=pool or MODE=vmm") }
$1=="allocation" || $1=="vmm" || $1=="flushed" {
    if(!pid) pid=$2
    if($2!=pid || closed) fail("multiple workers or late event")
}
$1=="flushed" { closed=1 }
$1=="allocation" && MODE=="pool" && $6==3 {
    if(NF!=9 || $3!=0 || ("t"$5)<last || $9<=0) fail("invalid or unordered device activity")
    last="t"$5
    if($7==1 && !($8 in blocks)) {
        blocks[$8]=$9
        allocations++
        change($9)
    } else if($7==2 && blocks[$8]==$9) {
        change(-$9)
        delete blocks[$8]
    } else fail("unmatched device activity")
}
$1=="vmm" {
    if(MODE!="vmm" || NF!=6) fail("unexpected mapping")
    h=$4
    addr=$5
    if($3=="create" && !(h in handles) && $6>0) {
        id=++allocations
        handles[h]=id
        refs[id]=1
        size[id]=$6
        change($6)
    } else if($3=="map" && (h in handles) && !(addr in mapped) && $6>0 && $6<=size[handles[h]]) {
        mapped[addr]=handles[h]
        extent[addr]=$6
        refs[mapped[addr]]++
        mappings++
    } else if($3=="release" && (h in handles)) {
        drop(handles[h])
        delete handles[h]
    } else if($3=="unmap" && (addr in mapped) && extent[addr]==$6) {
        drop(mapped[addr])
        delete mapped[addr]
    } else fail("unsupported or unmatched VMM event")
}
END {
    if(error) exit 2
    if(!closed || !peak || live || (MODE=="vmm" && !mappings)) fail("incomplete memory trace")
    printf "{\"mode\":\"%s\",\"allocations\":%d,\"mappings\":%d,\"peak_bytes\":%.0f}\n",MODE,allocations,mappings,peak
}
