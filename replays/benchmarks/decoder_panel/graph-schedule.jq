def require($ok): if $ok then . else error("invalid paired schedule or manifest") end;
def digest: type=="string" and test("^[0-9a-f]{64}$");
def valid: .=="scalar" or .=="matrix" or .=="ffn-matrix" or .=="mixer-matrix";
def policy:
    if valid then {delta:.,gqa:.}
    elif .=="delta-matrix" then {delta:"matrix",gqa:"scalar"}
    elif .=="gqa-matrix" then {delta:"scalar",gqa:"matrix"}
    elif type=="string" and test("^delta=[a-z-]+,gqa=[a-z-]+$") then
        capture("^delta=(?<delta>[a-z-]+),gqa=(?<gqa>[a-z-]+)$") |
        require((.delta|valid) and (.gqa|valid) and .delta!=.gqa and
            ([.delta,.gqa]|sort)!=["matrix","scalar"])
    else error("expected an explicit tail policy") end;
. as [$build,$config] |
require(length==2 and ($build.exports|keys)==["decoder.onnx","decoder.pt2"] and
    all($build.exports[];digest) and ($build.checkpoints|keys)==["onnx","pt2"] and
    $build.checkpoints.pt2==$build.checkpoints.onnx and
    ($build.checkpoints.pt2|keys)==["config.json","model.safetensors","tokenizer.json"] and
    all($build.checkpoints.pt2[];digest) and $config.model_type=="muxrt_blocks_v1" and
    ($config.blocks|type=="array" and length>0)) |
# Installation tests can exercise worker defaults. Timing qualification still
# requires the explicit, independently selected schedule.
($ARGS.named.install==true and
    (($build|has("execution")|not) or $build.execution=={prefill_tail:null,rounding:"graph"})) as $defaults |
(if $defaults then null else ($build.execution.prefill_tail|policy) end) as $modes |
(if $build|has("execution") then $build.execution.rounding else "native" end) as $round |
require(($round=="native" or $round=="graph") and all($config.blocks[];
    (.kind=="delta" or .kind=="gqa") and
    (if $defaults then has("prefill_tail")|not else .prefill_tail==$modes[.kind] end) and
    (if $round=="graph" then .rounding=="graph" else (has("rounding")|not) end))) |
{prefill_tails:(if $defaults then null else [$config.blocks[].prefill_tail] end),
 rounding:(if $round=="graph" then "graph" else null end)}
