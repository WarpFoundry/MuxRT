# Local GB206 weight audit

The [export procedure](../local-greedy/#export-provenance) was repeated with
a fresh local development key. The resulting [core ID](preflight.json)
identifies this preparation only. Flare 0.8.0 verified signatures and
32.0 GiB of stored data. The original checkpoint passed the file manifest.

| Check | Result |
|---|---|
| Packed codes and block scales | 30,720 routed projections matched over 40 layers |
| Global weight multipliers | 30,720 matched after undoing the exact power-of-two packing adjustment |
| Activation calibration | 30,720 unit inputs differed from the original input scale reciprocals |
| [Resident tensor search](resident.json.gz) | 1,212 of 1,216 matched, 3,781,724,416 bytes. 951 had a unique match |
| Remaining four PLE tensors | Table global scale, layer multipliers, head moduli and offsets matched the embedded manifest |
| PLE table | 128 weight and 128 scale slices matched, 10,240,229,376 and 1,280,028,672 bytes respectively |
| Tokenizer | Byte identical. Chat template matched after stripping generation and cache annotations |

The reciprocal check deliberately returns a failure. In Hyperflare Recipes
00a856a, `recipes/qwen38/weights.py` passes calibration vectors only for
A4 or A4 prefill. In `components/weights.py`, the NVFP4 A16 branch prepares
weight scales without the A4 input vectors. The [serialized graphs](graph-precision.json)
show W4A16 fused calls and zero packed A4 quantize or GEMM calls for
plain prefill and decode. These findings neither establish full arithmetic
equivalence nor explain repeat variability. Content matches alone do not
prove which graph operands read the matched regions.

## Repeat the audit

Use the original checkpoint, pinned layout and independently verified local
core. Supply the local public publisher file. The following commands run
from the repository root after the service's stored data verification.
Use a scratch directory for TMP and the same native JSON headers as
[the original verification](../verify-weights.sh).

```sh
set -eo pipefail
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
d=$e/reference-repeat
bash "$e/verify-input.sh" "$SOURCE"
echo "fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb  $LAYOUT" | sha256sum --check --strict -
"$FLARE" inspect "$CORE/model.safetensors" --publisher-keys "$PUBLIC" --json --all >"$TMP/info"
jq -es -f "$e/flare-local/preflight.jq" "$TMP/info" | cmp - "$d/preflight.json"
for name in lookup routed scales resident graph-precision;do
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include -Iextensions/mixed-moe \
        "$e/verify-$name.cpp" -l:libzstd.so.1 -o "$TMP/$name"
done
"$TMP/graph-precision" "$CORE/model.safetensors" \
    "$CORE/deployments/gb206-tp1-pool/rank-0/graphs.safetensors" --gb206-native |
    cmp - "$d/graph-precision.json"
bash "$e/verify-table.sh" "$SOURCE" "$LAYOUT" "$CORE"
"$TMP/lookup" "$SOURCE" "$CORE" --gb206-native
"$TMP/routed" "$SOURCE" "$CORE" --gb206-native
"$TMP/resident" "$SOURCE" "$LAYOUT" "$CORE" "$TMP/info" --gb206-native |
    cmp - <(gzip -dc "$d/resident.json.gz")
# Expected to fail on the activation calibration difference documented above.
"$TMP/scales" "$SOURCE" "$CORE" "$TMP/info" --gb206-native
```
