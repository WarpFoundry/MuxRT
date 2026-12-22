# jq -s -f windows.jq run1.json run2.json ...
# Local vs local only. Refuse to summarize a changed answer or score.
def nat: type=="number" and isfinite and .>=0 and floor==.;
def valid:
    (.arrival_ns | type=="array" and length==16 and .[0]>0 and all(.[];nat) and .==sort) and
    (.ids | type=="array" and length==16 and all(.[];nat)) and
    (.token_logprobs | type=="array" and length==16 and all(.[];type=="number" and isfinite and .<=0));
def median: sort | (.[3]+.[4])/2000000;
def latency($side):
    map(.[$side].arrival_ns) |
    {first_ms:(map(.[0])|median),decode15_ms:(map(.[15]-.[0])|median)};
def choices: [.samples[].local | [.ids,.token_logprobs]];
.[0] as $ref |
if length==0 or any(.[];
    .peer!="self" or .mode!="windows" or .greedy_verified!=true or
    (.self_prefill_chunk|nat and .>0|not) or
    .text_tokenizer_sha256!=$ref.text_tokenizer_sha256 or .panel_sha256!=$ref.panel_sha256 or
    ([.text_tokenizer_sha256,.panel_sha256]|any(.[];test("^[a-f0-9]{64}$")|not)) or
    (.samples|length)!=30 or choices!=($ref|choices) or
    any(.samples|to_entries[]; .key as $i | .value |
        .case!=$i or .warmup!=($i<6) or .local_first!=($i%2==0) or .length!=[16,128,512][$i%3] or
        (.local|valid|not) or (.peer|valid|not) or .local.ids!=.peer.ids or
        .local.token_logprobs!=.peer.token_logprobs))
then error("invalid window run or inconsistent generation") else
map({cap:.self_prefill_chunk,buckets:(.samples[6:]|group_by(.length)|
    map({tokens:.[0].length,original:latency("local"),limited:latency("peer")}))}) end
