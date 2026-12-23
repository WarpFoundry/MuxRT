# Package, scheduling and device plugin boundaries

The rebuilt release controller is identified by SHA-256 in each language receipt and the NPU, Omni and mixed-workload records. The shared worker clock and trace options were unchanged for corresponding workloads. The controller resolves the device class at deployment. A package chooses its repeatable phases at activation or in its runner. The instance checks the yield hint between completed steps. [Architecture](../../../../docs/multi-model-execution.md)

## Device and package verification

The Intel NPU regression loaded the same compiled DDIM release twice. The built-in provider used the PCI queue name. An external registration published the same queue under the `tile` family and passed the driver address to its graph context. Both runs executed three denoising steps, returned identical latent coordinates, and reserved 145 MiB of shared host memory. The graph provider reported 367,476 bytes backed by three graphs. The device busy counter advanced in both runs. [Device receipts](npu-queue.json) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/plugins/npu_queue_class.py)

On CUDA, dense and packed DDIM releases matched their numerical references through the SDK and service. The minimal runtime installed a release and subsequently ran it offline. The Omni Thinker returned matching reference tokens for image, audio and combined inputs. Two sessions also interleaved on its fixed-grant worker. The four-step grouping policy applied only to the text phase. [DDIM](packaged.json) · [Omni](omni.json.gz)

## Frozen generation panels

Each panel ran one request at a time with the same installed package revision, grant, worker affinity, stop policy and prompt sequence as its predecessor. The final controller reproduced all 388 reference sequences. Decode and whole-request rates are total tokens divided by total time for that metric. Deltas use the previous matched historical high for each metric. One start per panel cannot establish the cause of a sub-percent difference. [Reference series](../owner-routing/catalog-selectors/README.md) · [Rates and thresholds](summary.json)

| Panel | Requests | Decode tok/s | Whole-request tok/s | Decode delta | Whole-request delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| [08b-long](language/08b-long-receipt.json) | 128 | 359.69 | 344.62 | -0.103% | -0.209% |
| [08b-short](language/08b-short-receipt.json) | 48 | 365.29 | 329.62 | -0.274% | -0.543% |
| [4b-long](language/4b-long-receipt.json) | 64 | 123.91 | 118.84 | -0.137% | -0.112% |
| [4b-short](language/4b-short-receipt.json) | 42 | 248.51 | 217.87 | -0.106% | -0.057% |
| [8b-long](language/8b-long-receipt.json) | 64 | 111.48 | 98.58 | -0.127% | -0.100% |
| [8b-short](language/8b-short-receipt.json) | 42 | 215.63 | 186.64 | -0.192% | -0.238% |

## Concurrent model scheduling

Whisper, BGE, MTP generation and a decision model shared one GPU. Their package revisions, initial grants, CPU affinity, audio, long embedding input, generation tokens, control vectors and final transcript matched the previous replay. Cancellation completed and the fixed grants remained in place. Median and nearest-rank P95 below use six observations per role, measured from scheduled arrival to completion. For audio the interval starts at the audio boundary. P95 is the maximum of these six observations. [Request and resource traces](mixed.json.gz)

| Role | Previous median / P95, ms | Release median / P95, ms |
| --- | ---: | ---: |
| generation | 369.95 / 404.06 | 368.59 / 401.66 |
| embedding | 21.99 / 26.42 | 20.34 / 23.84 |
| decision | 6.54 / 11.46 | 4.97 / 9.28 |
| audio | 30.65 / 61.84 | 28.14 / 60.09 |
