# muxrt stream emits ordered replies without echoing request IDs.
def valid:
    (.ok.token_ids|type=="array" and length==1 and
        (.[0]|type=="number" and .>=0 and .==floor)) and
    (.ok.token_logprobs|type=="array" and length==1 and
        (.[0]|type=="number" and isfinite and .<=0));
$data[0].rows as $rows | ($rows|length) as $n |
if ($data|length)!=1 or $n==0 or length!=2*$n or any(.[];valid|not)
then error("incomplete or invalid forward/reverse capture") else
. as $stream |
{worker_sha256:$worker, checkpoint_sha256:$checkpoint, quality_sha:$panel,
 tokenizer:$data[0].tokenizer,
 rows:[range($n) as $i |
    $stream[$i].ok as $f | $stream[-1-$i].ok as $r |
    {id:$rows[$i].id,token:$f.token_ids[0],score:$f.token_logprobs[0],
     reverse:$r.token_ids[0],reverse_score:$r.token_logprobs[0]}]}
end
