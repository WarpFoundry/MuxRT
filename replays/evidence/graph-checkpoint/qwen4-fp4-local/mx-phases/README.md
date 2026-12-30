# MXFP8 activation precision by phase

## Flare device records

Across two sets of five rounds and three prompt sizes (16, 128, 512),
every measured Flare prefill interval contained 168 dense GEMMs with
E4M3 type names, 168 quantization calls and three MXFP8 GEMVs with
BF16 input and output pointer types. Each following 15-token decode
interval contained 2,565 such GEMVs and zero of those GEMMs or
quantization calls. The [archived windows](trace.tsv) include both
the [GB206 replay](../gb206-replay/) and [second capture](../scattered-reads/).

The table shows launch counts per step. The GEMV columns give grid
size in blocks. The 16-channel tile makes the widths below consistent
with the checkpoint. Launch dimensions alone cannot establish bindings.

| Phase | Dense | Quantization | 40 | 64 | 128 | 576 | 772 | 15520 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 168 | 168 | 0 | 1 | 1 | 0 | 0 | 1 |
| Decode | 0 | 0 | 10 | 40 | 80 | 10 | 30 | 1 |

* The 640-wide index projections and 9,216-wide QKV groups each
  correspond to ten attention layers. The 12,352-wide input groups
  correspond to thirty recurrent layers.
* The shared experts have 1,024 gate/up outputs and 2,048 down outputs.
  Attention and recurrent layers also project back to 2,048. The
  vocabulary has 248,320 outputs.
* Prefill dense symbols contain dimensions 2048, 4096 and 512 in
  counts 89, 40 and 39 respectively. The three remaining GEMV shapes
  are consistent with a terminal shared branch and vocabulary readout.

The pinned [FlashInfer kernel](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/gemm/blockscaled/_mxfp8_tc_gemv.py#L1-L13)
expands scaled E4M3 weights for BF16 matrix multiplication with FP32
accumulation. The [quantizer](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/gemm/blockscaled/_quantize_cute.py#L525)
uses the peak relative to 448 for MXFP8 rows. The native worker rounds
MX inputs in 32-element groups in both phases. This is a separate
issue from [routed W4A16 activation vectors](../live-bindings/).
Neither trace counts nor token agreement establish arithmetic parity.

## Fixed-history experiment

Take every measured Flare trajectory from both the client and device
runs of both captures. These are 60 records on 15 distinct random
prompts. Repeats share inputs and sometimes outputs. Preserve every
trajectory, including disagreements. For each position, record MuxRT's
own greedy ID and the log probability assigned to Flare's emitted ID.
Then feed the recorded Flare ID as the next input. This keeps the same
history even when predictions diverge. Never use these forced steps
to score accuracy or claim generation speed.

The temporary native stream changes only activation rounding. It uses
the [host input plan](../input-cache/), original weight types and scales,
FP32 dot reductions and FP32 output scores. No change to routed experts,
KV format or scheduling. Policy 0 is the control. Policy 1 passes BF16
inputs directly during decode. Policy 2 also bypasses the activation
rounding in the last shared expert and vocabulary projection of prefill.
These terminal outputs do not update earlier KV or recurrent state.

| Policy | First ID matches / 60 | Decode ID matches / 900 | 16 / 128 / 512 matches, each out of 300 | Decode mean / median absolute log probability difference |
|---|---:|---:|---:|---:|
| 0 | 48 | 804 | 253 / 271 / 280 | 0.1971 / 0.0876 |
| 1 | 48 | 820 | 268 / 275 / 277 | 0.1999 / 0.0759 |
| 2 | 48 | 820 | 268 / 275 / 277 | 0.1999 / 0.0759 |

The direct decode trial gained matches in each of the four capture
groups, but lost three at 512 tokens and increased mean absolute error.
Policy 2 reduced mean first-position error from 0.3026 to 0.2783.
Keep the installed worker unchanged. The previous [question trial](../vocabulary-rounding/)
also showed losses under terminal changes. Random prompts cannot replace
the quality gate. No Flare process was launched for this offline replay.

## Replay

Run `bash check.sh` here to recheck the 30 trace windows, all 21 free
control sequences against the prior service run and the forced results.
The report checks that policies 0 and 1 agree on first predictions and
scores, and that policies 1 and 2 agree after the first position.
Capture indices 0–3 are GB206 client, GB206 device, second client,
second device. Each row stores the winning IDs and, for forced runs,
the log probabilities of the supplied IDs after full-vocabulary
normalization using a double precision sum.

For a fresh GPU run set CUDA_HOME and the nlohmann include path as for
the mixed worker. Use `bash replay.sh "$MODEL" "$LAYOUT"` here with the
original checkpoint and audited AxonMill layout. The script builds the
diagnostic patch against 9d105b55 in a disposable directory. Its phase
switch belongs to the single-threaded replay only.

## Repeated histories

[Grouping by prompt and exact preceding IDs](history.json) separates
reference disagreement from early branching. Four captures agreed on
the first ID on 11 of 15 prompts. Of 386 distinct decode histories,
123 appeared four times with the same winner, three appeared four times
with different winners, and 260 appeared fewer times because generation
had branched. Together they account for all 900 recorded decode steps.

On the 123 unanimous histories the control matched 112 winners and
direct decode matched 114, gaining five and losing three. All policies
matched ten of the eleven unanimous first IDs. For non-unanimous
histories, coverage counts predictions seen among the recorded IDs,
with no choice of a reference for scoring. Gains and losses count
only histories with one observed winner. The four-capture comparison
retains the original record-weighted totals above.
