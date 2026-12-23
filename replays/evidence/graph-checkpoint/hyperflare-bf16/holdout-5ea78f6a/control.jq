def valid_token: type=="number" and isfinite and .>=0 and floor==.;
def correct: map(select(.token==.answer)|.id);
def measure($baseline;$candidate):
    ($baseline|correct) as $a | ($candidate|correct) as $b |
    {before:($a|length),after:($b|length),lost:($a-$b),gained:($b-$a),
     matches:([$baseline,$candidate]|transpose|map(select(.[0].token==.[1].token))|length)};
. as [$p,$s,$m,$d] |
if length!=4 or $s.panel_sha256!=$sha or $s.checkpoint_sha256!=$digest or
    $s.tokenizer!=$p.tokenizer or ($s.samples|length)!=384 or
    (any($s.samples[]; (.token|valid_token|not))) or
    ([$p.rows[]|[.id,$p.letters[.answer]]])!=([$s.samples[]|[.id,.answer]]) or
    any([$m,$d][];
        .quality_sha!=$sha or .tokenizer!=$p.tokenizer or
        ([.rows[]|[.id,.answer]])!=([$s.samples[]|[.id,.answer]]))
then error("unmatched source or runtime") else . end |
{model:$model,source_to_graph:measure($s.samples;$m.rows)}
+ (if $model=="0.8" then {} else
    {source_to_direct:measure($s.samples;$d.rows),direct_to_graph:measure($d.rows;$m.rows)}
   end)
