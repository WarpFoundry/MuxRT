# Single-call native graph inference

One physical Intel NPU ran a fixed compiled MNIST graph with one request at a time. The new and previous controllers used the exact same newly built native worker. The previous controller used its ordinary open and tick commands. The new controller negotiated a stateless terminal call. The third arm used the pre-composition controller and its original native executable. All arms checked the graph's answer, measured device activity and independently compared SDK and service results. The current controller also loaded the earlier worker without the new capability. Variable-width and invalid-row behavior was verified on the new worker.

| Client wall clock | Single call, median/P95 µs | Same worker, two calls | Pre-composition reference |
| --- | ---: | ---: | ---: |
| Inherited CPUs, 4 starts × 101, no extra warm-up | 915 / 1325 | 1125 / 2007 | 1332 / 1603 |
| CPUs 0–7, 4 starts × 301 after 64 warm requests | 1732 / 2122 | 1668 / 2280 | 2144 / 2661 |

The short run improved over both the paired controls and the earlier frozen median of 1095 µs. In the warmed run the single-call median was 64 µs higher than the same-worker two-call control. Both methods beat the earlier frozen pre-composition median of 2031 µs. Start-to-start variability and both tails are reported. Pools, graph precision, device and request shape were held constant. Pooling uses the individual service round trips and inclusive P95 interpolation.

Reproduce with `replays.plugins.npu_warmup` using the options in the [input-frame comparison](../native-input/README.md). For the two-call control use the previous controller with the new native worker. The execution order for each CPU setting was one, two, history, history, two, one, two, history, one, one, history, two. [Per-start statistics and executable identities](summary.json) · [Request samples, accelerator receipts, fallback and batching checks](trials.json.gz)

A second warmed crossover ran eight independent starts in two/one/one/two/one/two/two/one order. The single call measured 1731 µs median and 2138 µs P95, against 1749 and 2310 µs for two calls with the same worker and graph. The relative median changed direction between the two warmed experiments. The single call improved P95 in each. [Second crossover](warmed-repeat.json) · [Raw responses and samples](warmed-repeat.json.gz)
