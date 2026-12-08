# Numeric diff for the execution-model roadmap

Every item of the execution-model roadmap in [the development plan](../../../docs/development-plan.md#执行模型优化路线) must keep inference results unchanged. To check a change, run the same input through the old path and the new path. Dump one logits row per position to JSON, either as a list of rows or as `{"logits": [[...], ...]}`. Log-probabilities also work, because each row is normalized before comparison. Then compare the two dumps:

```sh
python3 src/products/muxrt/tools/logits_diff.py base.json new.json --top-k 5 \
  --max-kl 1e-3 --min-top-k 0.99 --min-top1 1
```

The report gives the mean and maximum KL(base‖new) in nats, the top-1 match rate, the top-k agreement and the first position whose top-1 token differs. The exit status is 1 when any threshold given on the command line fails. `--rows` adds per-position figures.

`logits_diff.py metrics receipts.jsonl` sums the execution-model receipts in a file of JSON lines:

- pool: granted, used and revocable MiB;
- prefix: hit tokens, hit pages and copy-on-write pages;
- graph: hits and misses;
- speculation: proposed and accepted tokens.

It also derives the graph hit rate and the speculative acceptance rate. Fields missing from a receipt count as zero, so receipts from items not yet delivered do not break the readout.

The tool needs neither NumPy nor a device library. `test_logits_diff.py` runs with the automated suite.
