# Remeasuring fixed previews during an upgrade

MuxRT 5aa03f42 with the ar-FnxaNddp preview host, AxonMill 328f2bc,
RTX 5060 Ti, CUDA 13, one BF16 session. Both fast builds matched the
physical plan and weight digests in the [step suite](../step-suite/).
The worker has since changed, so the previous release decision cannot
qualify these packages. No external baseline was rerun.

Each optimizer competition measured 13 plans in two rounds across ONNX
and Torch Export. Both retained combined_graph. The baseline and final
packages matched on host, worker, weights, deployment and manifest.
The reports verify selection, not a speed increase over the fast builds.

From MuxRT, run the offline check with the standalone decoder optimizer.

```sh
D=replays/evidence/graph-checkpoint/protected-preview
python3 -B "$D/recheck.py" "$OPTIMIZER"
```

For each checkpoint use separate output directories on the CUDA host.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" fast
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" upgraded \
  --auto-tune 128 --decode-first --protect-from fast/sources.json
```

The two receipts are saved as sources.json and upgrade.json. The archived
run and policy files were copied from the optimizer's temporary competition
directory before cleanup. The SmolLM2 test replaced the temporary shell
script during execution, causing a parse error after the output rename.
The relocated bundle passed a separate cold and warm smoke check and the
selection replay passed. Qwen3 ran the final script to successful exit.
