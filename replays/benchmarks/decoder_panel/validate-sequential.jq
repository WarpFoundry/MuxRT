def index_value: type=="number" and isfinite and .>=0 and floor==.;
def logprob: type=="number" and isfinite and .<=0;
def vector($n): type=="array" and length==$n;
def trial:
    (.ids | vector(16) and all(.[]; index_value)) and
    (.arrival_ns | vector(16) and all(.[]; index_value and .>0)
        and .==sort and .[15]>.[0]) and
    (.token_logprobs | vector(16) and all(.[]; logprob));
def valid:
    .before==[0,0,0] and .after==.before and
    (.rows | vector(384) and (map(.id)|unique|length)==384 and
        all(.[]; (.id|index_value) and (.answer|index_value) and
            (.token|index_value) and .token==.reverse and
            (.score|logprob) and (.reverse_score|logprob))) and
    (.first|vector(30)) and (.repeat|vector(30)) and
    all((.first[],.repeat[]);trial) and [.first[].ids]==[.repeat[].ids];
if length==2 and all(.[]; valid) then true
else error("incomplete, unstable or invalid sequential comparison") end
