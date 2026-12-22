# jq -es -f quality-regression.jq reference.json candidate.json
# Local regression check only. A timing or engine equivalence check is separate.
def digest: type=="string" and test("^[0-9a-f]{64}$");
def natural: type=="number" and .>=0 and floor==.;
def valid:
  (.panel_sha256|digest) and (.source_sha256|digest) and (.tokenizer|digest)
  and .orders==["forward","reverse"] and (.total|natural) and .total>0
  and (.answers|type=="array") and .total==(.answers|length)
  and (all(.answers[];has("logprob")|not) or
       all(.answers[]; .logprob|type=="number" and isfinite and .<=0))
  and .total==(.answers|map(.id)|unique|length)
  and all(.answers[]; (.id|natural) and (.token|natural)
      and (.correct|type=="boolean") and (.invalid|type=="boolean")
      and ((.correct and .invalid)|not))
  and .correct==([.answers[]|select(.correct)]|length)
  and .invalid==([.answers[]|select(.invalid)]|length);
def identity: [.panel_sha256,.source_sha256,.tokenizer,[.answers[].id]];
if length!=2 or (all(.[]; valid)|not) or (.[0]|identity)!=(.[1]|identity)
then error("invalid or mismatched quality reports") else . end
| . as [$ref,$new]
| [range($ref.total) as $i | $ref.answers[$i] as $a | $new.answers[$i] as $b
   | select($a.correct and ($b.correct|not)) | $a.id] as $lost
| {reference:$ref.correct,candidate:$new.correct,invalid:$new.invalid,lost:$lost}
| if .lost!=[] or .invalid>0 then error(tostring) else . end
