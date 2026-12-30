def valid:
  (.top|type=="object" and length==5 and all(.[];type=="number" and isfinite and .<=0))
  and .score==.top[.pred] and .score==(.top|map(.)|max);
def measure($native;$reference):
  if ($native|length)!=23 or any($native[];valid|not) then error("bad native rows") else
  [$reference[] as $r |
    [$native[]|select(.n==$r.n and .kind==$r.kind)] as $matches |
    if ($matches|length)!=1 then error("probe identity mismatch") else
    $matches[0] as $x |
    {n:$r.n,kind:$r.kind,hit:($x.pred==$r.pred),
     count:([$r.top|keys[] as $k|select($x.top|has($k))]|length),
     diff:(($r.score-$x.score)|if .<0 then -. else . end)}
    end] |
  def summary:{requests:length,matching_ids:map(select(.hit))|length,
               mean_common_top5:map(.count)|add/length,mean_max_score_error:map(.diff)|add/length};
  {prefix:map(select(.kind=="prefix"))|summary,
   short:map(select(.kind!="prefix"))|summary,
   groups:group_by([.kind,.n])|map({kind:.[0].kind,tokens:.[0].n}+summary)}
  end;
([$prefix[]|.kind="prefix"]+$short) as $ref |
if ($ref|length)!=324 or any($ref[];valid|not) or
   any($ref|group_by([.kind,.n])[];map(.repeat)|sort!=[range(if length==12 then 12 else 24 end)])
then error("bad reference rows") else
  {control:measure($control;$ref),trial:measure($trial;$ref)}
end
