# Check a non-streaming Flare /v1/completions reply against its raw request.
.choices[0].logprobs as $lp |
if .error!=null or (.choices|length)!=1 or .choices[0].index!=0 or
   .usage.prompt_tokens!=($row.tokens|length) or .usage.completion_tokens!=1 or
   .timings.prompt_n!=($row.tokens|length) or .timings.predicted_n!=1 or
   .timings.cache_n!=0 or (.timings.draft_n // 0)!=0 or
   ($lp.tokens|length)!=1 or ($lp.token_logprobs|length)!=1 or
   ($lp.top_logprobs|length)!=1
then error("invalid completion accounting for \($row.id)") else
    $lp.tokens[0] as $key | $lp.token_logprobs[0] as $score |
    if ($key|test("^token_id:[0-9]+$")|not) or ($score|type)!="number" or
       $score>0 or $lp.top_logprobs[0][$key]!=$score or
       ($lp.top_logprobs[0]|map(.)|max)!=$score
    then error("invalid greedy token for \($row.id)") else
        ($key|ltrimstr("token_id:")|tonumber) as $id |
        if $id>=248320 then error("token outside vocabulary") else
            {id:$row.id,input_ids:$row.tokens,token_ids:[$id],timings}
        end
    end
end
