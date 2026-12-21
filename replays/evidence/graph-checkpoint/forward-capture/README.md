# Original forward to paired BF16 inference

AxonMill a57d46c captured the evaluation forward, normalized its ATen graph
and wrote both standard ONNX and Torch Export. MuxRT used the installed
decoder-memory-27138b8 host with the graph worker and builder updates
through 470bb1a6 on one RTX 5060 Ti. The host and worker were frozen
before the branched module was written. All three pair receipts identify
the same binaries. Checkpoint rebuilds matched the measured deployment
files and weight audits byte for byte.

## A separate branch

[The example](branch.py) constructs a two-layer causal core with an extra
gated residual path and independent readout. The outer module exposes no
model family. Both native imports returned the [same 32 generated IDs](branch.json)
as full-prefix recomputation with the original CPU model, including
requests crossing the 16-row prefill boundary. This exercises direct
native execution. It does not certify a particular service concurrency level.

From the AxonMill checkout, use a trusted environment with the export
dependencies and set D to this directory's absolute path.

```sh
PYTHONPATH="$PWD" python3 "$D/branch.py" "$HOST" "$ROOT/branch"
```

## Frozen choice panel

From the MuxRT checkout set QWEN and SMOL to the two local checkpoints,
PANEL to the original prefix panel, and ROOT to a fresh scratch directory.
Use a standalone AxonMill optimizer. Build each pair using the corresponding
SOURCE and NAME (smol or qwen), then run quality.py once for both pairs.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$SOURCE" --capacity 640 \
  --prefill-rows 512 --stream-turns 16 --compact-diagnostics --audit-weights \
  --pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary \
  --output "$ROOT/$NAME-body"
PYTHONPATH="$PWD" python3 "$D/quality.py" "$HOST" "$PANEL" "$QWEN" "$SMOL" "$ROOT"
```

The control uses uncached Transformers eager attention on GPU in BF16.
Both native frontends agreed in both question orders. Their 384 answers
per checkpoint matched the previous [native captures](../auto-tune-suite/).
Peer comparisons use that suite's recorded answers.

| Checkpoint | Parameters audited | Native correct | Eager correct | Different IDs vs eager | Correct only on peer relative to native |
|---|---:|---:|---:|---:|---|
| SmolLM2-135M-Instruct | 272 | 44 | 43 | 8 | SGLang 217 |
| Qwen3-0.6B | 311 | 86 | 84 | 20 | vLLM 23 and 105, SGLang 224 |

The eager control also missed all four listed zero-based indices.
This does not establish numerical equivalence, excuse lost answers or
qualify performance. No external engine was retimed in this run.
