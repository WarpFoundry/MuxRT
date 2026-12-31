def token: type=="string" and test("^token_id:(0|[1-9][0-9]{0,5})$") and (split(":")[1]|tonumber)<248320;
def score: type=="number" and isfinite and .<=0;
def winners: .top|map(.) as $scores|to_entries|map(select(.value==($scores|max))|.key)|sort;
def check($ok;$msg): if $ok then . else error($msg) end;
def routed: ["decode1","prefill128-no-mtp","prefill256-no-mtp","prefill512-no-mtp","terminal_prefill512-no-mtp"];
def capacity:
  if .=="prefill128-no-mtp" then 128
  elif .=="prefill256-no-mtp" then 256
  elif .=="terminal_prefill512-no-mtp" then 512
  else error("unexpected launch") end;
def ordered($base;$size;$pass;$from):
  . as $i | check(.pass==$pass and [.id,.tokens]==$size and .id==$base[0];"question order") |
  check(.start==$from and (.end|type=="number" and .==floor) and .end>=.start+2 and
        .end<=($events|length);"event boundaries") |
  check((.pick|type=="number" and .==floor and .>=0 and .<248320) and
        (.top|type=="object" and length==5 and
          (to_entries|all(.[];(.key|token) and (.value|score)))) and
        (winners|index("token_id:"+($i.pick|tostring)))!=null;"top five") |
  $events[.start:.end] as $calls |
  check($calls[0]=={event:"launch",match:""} and
        all($calls[1:][];.event=="launch" and (.match|type=="string"));"unexpected graph launch") |
  ($calls[1:]|map(.match|capacity)) as $path |
  check(($path|add)>=.tokens;"insufficient graph capacity") |
  {pass,id,tokens,pick,top,path:$path,tied:((winners|length)>1)};
def verify_catalog:
$catalog[0] as $c |
check(.[0:2]==[{"event":"loaded","graphs":19,"symbols":3},{"event":"ready"}];"startup") |
([routed[] as $name | $c[$name] |
  check(.operands.direct_activation_scale_arguments==0 and .operands.gather_to_fused_paths==.a16_fused;"operands") |
  {event:"instantiate",kernels:.kernel_nodes,observed:(3*.a16_fused),match:$name}] +
 [32,16,16,12,1 | {event:"instantiate",kernels:.,observed:0,match:""}]) as $graphs |
check((.[2:12]|sort)==($graphs|sort) and .[12]=={event:"launch",match:""};"construction");
