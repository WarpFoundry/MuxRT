# Inputs are two orders per graph path for the previous and current reference.
def require(test; message): if test then . else error(message) end;
def matches_for($side):
  [.[] | . as $row | ($row, $row.reverse) | select(.[$side]==$row.answer) | $row.id] | unique;
def changes($side):
  [transpose[] | select([.[] | (.,.reverse) | .[$side]] | unique | length>1) | .[0].id];
def valid_order: [.local,.local_logprob,.peer,.peer_logprob] | all(.[]; type=="number" and isfinite);
require(all(.[]; all(.samples[]; valid_order and (.reverse|valid_order))); "incomplete prediction") |
require(length==4 and all(.[]; .greedy_verified and (.samples|length)==384); "expected four captures") |
require((map([.panel_sha256,.text_tokenizer_sha256,[.samples[] | [.id,.answer]]]) | unique | length)==1; "panel mismatch") |
map(.samples) |
require(changes("local")==[] and changes("local_logprob")==[]; "MuxRT output changed") |
(flatten(1) | matches_for("local")) as $mux |
(.[0:2] | flatten(1) | matches_for("peer")) as $old |
(.[2:] | flatten(1) | matches_for("peer")) as $new |
{mux_correct:($mux|length), old_correct:($old|length), new_correct:($new|length),
 missed:(($old+$new|unique)-$mux), changed_choices:changes("peer"),
 old_score_drift:(.[0:2]|changes("peer_logprob")), new_score_drift:(.[2:]|changes("peer_logprob")),
 changed_scores:changes("peer_logprob")}
