# Long input warmup and repeatability

The additional warmup did not stabilize Hyperflare 0.7.8. Across
four independent processes, both engines repeated all 384 choices.
MuxRT repeated every score. The peer scores below changed between
forward and reverse passes within a single process.

| Run | Additional requests | Peer score changes by question ID |
|---|---:|---|
| 1 | 0 | 4896 |
| 2 | 12 | 4679, 4832 |
| 3 | 12 | 4896 |
| 4 | 0 | 4896 |

Inputs 4679, 4832 and 4896 contain 553, 559 and 585 tokens respectively.
Each engine made 3,072 scored predictions and got 109 (MuxRT) or
106 (Hyperflare) correct per 384-question pass. The small number of
runs cannot establish whether warmup increased drift. This test does
not identify the selected graph. See the [separate launch probe](../window-service/schedule/).

We used the [installed candidate](../paired-candidate/) with direct
0.8B import, base residency and the same independent peer command,
RTX 5060 Ti 16 GiB, BF16 weights and KV, one session, 1024 context,
greedy top-1 and no draft or prefix reuse. Each process first saw
the standard 30 timing requests. For runs 2 and 3 each engine then
processed four cycles of synthetic inputs of lengths 513, 768 and
1023, one generated token each. Scored prompts retained their original
order and were then repeated in reverse, swapping which engine ran first.

The launcher initially reused the outer loop counter. We relabeled
the second directory in chronological order and launched the fourth
process separately after a directory collision stopped the driver
before startup. All four completed captures are included.

Run the [order study](../../../../benchmarks/decoder_panel/README.md#check-score-changes-when-request-order-reverses)
to repeat. Recompute the diagnostic with the original questions file.

```sh
bash ../../../../benchmarks/decoder_panel/order-report.sh \
    ../../hyperflare-baseline/samples.json "$QUESTIONS" . | cmp - report.json
```

The release protocol is unchanged. These diagnostic runs cannot replace
a paired quality capture.
