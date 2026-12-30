def check($ok;$msg): if $ok then . else error($msg) end;
def routed: ["decode1","prefill128-no-mtp","prefill256-no-mtp","prefill512-no-mtp","terminal_prefill512-no-mtp"];
def submissions:
  if .<=128 then "prefill128-no-mtp"
  elif .<=256 then "prefill256-no-mtp"
  elif .<=512 then "terminal_prefill512-no-mtp"
  else (if .>1024 then "prefill512-no-mtp" else "terminal_prefill512-no-mtp" end), (.-512|submissions)
  end;
$catalog[0] as $c |
check(.[0:2]==[{"event":"loaded","graphs":19,"symbols":3},{"event":"ready"}];"startup") |
([routed[] as $name | $c[$name] |
  check(.operands.direct_activation_scale_arguments==0 and .operands.gather_to_fused_paths==.a16_fused;"operands") |
  {event:"instantiate",kernels:.kernel_nodes,observed:(3*.a16_fused),match:$name}] +
 [32,16,16,12,1 | {event:"instantiate",kernels:.,observed:0,match:""}]) as $graphs |
check((.[2:12]|sort)==($graphs|sort);"graph construction") |
([range(15)|16,128,512]+[129,257,513,1025]) as $sizes |
check($usage==[$sizes[]|{prompt_tokens:.,completion_tokens:16,total_tokens:(.+16),prompt_tokens_details:{cached_tokens:0}}];"usage") |
.[12:] as $actual |
(["",(range($sizes|length) as $i | $sizes[$i] | "",
  (if .<=128 and $actual[2+17*$i].match=="prefill256-no-mtp" then "prefill256-no-mtp" else submissions end),(range(15)|"decode1"))] | map({event:"launch",match:.})) as $launches |
check(.[12:]==$launches;"unexpected event or submission order") |
{requests:($usage|length),launches:($launches|group_by(.match)|map({graph:.[0].match,count:length})),
 routed_paths:([$launches[]|select(.match!="")|$c[.match].a16_fused]|add)}
