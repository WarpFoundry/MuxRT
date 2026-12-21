# Measuring graph candidates from an installed builder

The host was built in release mode with native-chat. The builder came
from .github/scripts/package-graph-builder.sh with sm_120, checked by
.github/scripts/smoke-graph-builder.sh and extracted next to the host.
The installation also included a muxrt-cuda-probe executable. The
builder archive SHA-256 was
`4ae1eaf05848a205ba4a48760aad0e7d6bd19a2a748e84dab77cb71ae165a678`.

AxonMill 46017bb ran outside both source directories with only the
AxonMill root on PYTHONPATH. Neither builders nor replays was importable.
No measurement override was supplied. Each competition invoked
`muxrt import --graph --measure` on the same installation, first for
ONNX and then for Torch. The host recorded seven repetitions per input
and launch order on one RTX 5060 Ti. AxonMill checked the reports,
selected the artifact, and asked the installed builder to validate it.

| Directory | Competition | Session MiB limit | Outcome |
| --- | --- | ---: | --- |
| regions | compete_regions | 1 | Original retained. Incorrect native candidate excluded before timing. |
| matrix | compete_matrices | 4 | Original retained for widths 1, 2, 4 under round-robin. |
| burst | compete_decoder | 8 | Original retained for widths 1, 2 under round-robin. |
| model | compete_plans | 128 | Combined plan selected over original and paired. |

The model case used SmolLM2-135M-Instruct at capacity 160. Minimum
holdout ratios were 1.051 first token and 1.058 next 16 against the
original MuxRT plan. This verifies the installed contract. It does not
qualify the release against external engines.

## Offline verification

From MuxRT set AXONMILL to the absolute optimizer checkout and WORK to
an empty absolute directory. The standalone executable checks all four
decisions without a GPU or model files.

```sh
set -e
D="$PWD/replays/evidence/graph-checkpoint/installed-measurement"
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$WORK/optimizer")
for pair in regions:1 matrix:4 burst:8 model:128; do
  m=${pair%:*}
  "$WORK/optimizer" select-graph-v1 "$D/$m/run-0.json.gz" --repeat "$D/$m/run-1.json.gz" \
    --max-session-mib "${pair#*:}" --verify-policy "$D/$m/policy.json" > "$WORK/$m.json"
  cmp "$WORK/$m.json" "$D/$m/policy.json"
done
```

## Live inputs

Use the following procedures with absolute paths and seven repeats.
Run the competition commands outside MuxRT, omitting their old
`--measure replays.benchmarks.graph_variants:compare` override.

* [Static regions](../region-competition/README.md) uses the same custom
  call upgrades, CUDA test libraries and deliberately wrong candidate.
* [Matrix batching](../matrix-batching/README.md) uses the dynamic row
  exports and the two stored panels.
* [Graph plans](../plan-competition/README.md) uses the SmolLM2 export
  and cross_node proposer.
* [Grouped decoder](../scheduler-binding/README.md) uses the same two
  burst panels and a fresh synthetic BF16 checkpoint. Generate its bases
  from an empty directory with the following commands.

```sh
export PYTHONPATH="$AXONMILL"
python3 -B - <<'PY'
from pathlib import Path
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from axonmill.compilers.export_decoder import export
torch.manual_seed(42)
cfg = LlamaConfig(vocab_size=4096, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=64, attn_implementation="eager")
LlamaForCausalLM(cfg).bfloat16().save_pretrained("seed")
export(Path("seed"), Path("burst"), 32)
PY
for f in onnx pt2; do
  "$HOST" import --graph "burst/decoder.$f" "$WORK/base-$f"
done
```
