# Match only the four pinned SM120a images, after checking their digests.
function check(ok,why) {
    if (!ok) {print "unexpected scale path: " why >"/dev/stderr"; bad=1; exit 1}
}
function hex(s,   i,v) {
    for (i=3;i<=length(s);++i) v=16*v+index("0123456789abcdef",substr(s,i,1))-1
    return v
}
/^\.L_x_[0-9]+:/ {
    sub(/:$/,"",$1); labels[$1]=n+1; entry[n+1]=1
}
$1 ~ /^\/\*[0-9a-f]+\*\/$/ {
    n++
    pc[n]=substr($1,3,length($1)-4)
    sub(/^[^*]*\*[0-9a-f]+\*\/[ ]*/,"")
    gsub(/,| ;$/,"")
    if ($1~/^@/) {pred[n]=$1;sub(/^@[^ ]+ +/,"")}
    op[n]=$1; a[n]=$2; b[n]=$3; c[n]=$4; d[n]=$5; e[n]=$6
    if ($0~/c\[0x0\]/ || $1~/^LDC/) {
        check($1~/^LDCU?(\.64|\.128)?$/ && $3~/^c\[0x0\]\[0x[0-9a-f]+\]$/,"constant operand")
        off=hex(substr($3,8,length($3)-8))
        width=($1~/128$/ ? 16 : $1~/64$/ ? 8 : 4)
        for (k=off;k<off+width;k++) {
            check(k<1088 || k>=1096,"read of parameter 15")
            if (k>=1032 && k<1064) {
                check(!(k in read_at),"repeated scale operand")
                read_at[k]=n
            }
        }
    }
}
function audit(arg,off,   p,t,limit,raw,mask,idx,base,skip,to,i,m,l) {
    p=read_at[off]; t=read_at[off+8]
    check(t>0 && p>t+7 && p<t+20,"parameter load order")
    check(op[t]=="LDC" && !pred[t] && op[p]=="LDC.64","load width")
    limit=a[t]; raw=a[t+2]; mask=a[t+3]; idx=a[t+5]; base=a[p]
    check(op[t+2]=="LDG.E" && op[t+3]=="ISETP.GE.AND" && b[t+3]=="PT" &&
          c[t+3]==raw ".reuse" && d[t+3]==limit && e[t+3]=="PT","upper bound")
    check(op[t+4]=="VIMNMX.S32" && b[t+4]==raw && c[t+4]=="-0x1" && d[t+4]=="!PT","lower clamp")
    check(op[t+5]=="SEL" && b[t+5]==a[t+4] && c[t+5]=="0xffffffff" && d[t+5]=="!" mask,"reject high index")
    check(op[t+6]=="ISETP.GE.AND" && b[t+6]=="PT" && c[t+6]==idx &&
          d[t+6]=="RZ" && e[t+6]=="PT","reject negative index")
    skip=t+7
    check(op[skip]=="BRA" && pred[skip]=="@!" a[t+6],"branch")
    to=a[skip];gsub(/[^.a-zA-Z0-9_]/,"",to)
    for (i=t+1;i<skip;i++) check(!pred[i],"predicated bounds check")
    for (m=p+1;m<=p+12 && a[m]!=base;m++) {}
    check(op[m]=="IMAD.WIDE.U32" && b[m]==idx && c[m]=="0x4" && d[m]==base,"index stride")
    for (l=m+1;l<=m+4 && op[l]!="LDG.E";l++) {}
    check(op[l]=="LDG.E" && b[l]~("^desc\\[UR[0-9]+\\]\\[" base "\\.64\\]$") &&
          pred[p]==pred[m] && pred[m]==pred[l],"scalar read")
    check(labels[to]>l,"branch destination")
    for (i=t+1;i<=l;i++) {
        check(!entry[i],"alternate entry")
        if (i>skip && i<m) check(a[i]!=idx,"index overwritten")
        if (i>p && i<l && i!=m) check(a[i]!=base,"pointer overwritten")
    }
    print id,arg,pc[t],pc[skip],pc[p],pc[m],pc[l],128,512
}
END {
    if (bad) exit 1
    audit(10,1032)
    audit(11,1048)
}
