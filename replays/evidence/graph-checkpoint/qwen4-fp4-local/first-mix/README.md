# First hyperconnection input on RTX 5060 Ti

The first observed difference in this isolated prefill prefix is grouped
RMS normalization. Both embedding outputs, all four copies per row and
the FP32 gain vector agree byte for byte. The current worker differs in
91 BF16 values out of 25,165,824 after normalization. Each differing
BF16 encoding is one integer step away. A native reduction using adjacent
pairs agrees on every byte of both replay sets.

| Inputs | Positions | Groups with a difference | Different BF16 values, current / trial |
|---|---:|---:|---:|
| Eight archived 128-token prompts | 1,024 | 37 | 38 / 0 |
| Sixteen synthetic 128-token sequences | 2,048 | 53 | 53 / 0 |

## Independent prefix replay

Use only the [verified local GB206 build](../gb206-replay/). The offline
reference executable reads the plain prefill128-no-mtp graph. It resolves
kernel ordinals 33–35 (zero based) to the local embedding, four-way
expansion and grouped RMS normalization modules. It uses the captured
grid, block, dynamic shared memory and scalar values with new independent
buffers for a full 128-token sequence. It follows the table and gain
pointers through the device allocation's initializers. The table comes
from the misc weight payload and the gain from initial state. The
[artifact list](core.sha256) pins all five files used. No CUDA binaries,
activation tensors or weights are included here.

These are separate driver launches with synchronization between stages.
They omit scheduling, captured graph attributes and preceding metadata
preparation. They establish behavior on the supplied inputs. They cannot
prove the first divergence inside a live server request, the cause of
Flare variability or equality of any later layer. The MuxRT worker does
not load or call the independent reference.

The native program reads each original embedding row, repeats it four
times as in the decoder, computes 1 + weight in FP32 and launches the
production group_norm from fa0eb20d. The separate trial changes only the
normalization calculation. Its 256 lanes each take eight neighboring
BF16 values, sum four adjacent square pairs and combine neighboring
partial sums in a balanced tree before approximate reciprocal square root.
See the pinned [FlashInfer normalization](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/norm/hyperconnection/_cute.py#L146-L230)
and [reduction](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/_lib/intrinsics/reduction.py#L32-L69).
These observations apply to this combination of changes.

## End-to-end development check

**Rejected as a standalone engine change.** Replacing group normalization
in every Mixer (leaving lookup normalization untouched) changed 38 of
384 development predictions. The [panel](panel.json) lost 16 previously
correct answers and gained 11, moving from 245 to 240. Misses on common
successes of both [reference passes](../gb206-replay/) rose from 9 to 11.
Agreement with the individual passes moved from 336 and 341 to 339 and
337. The installed worker remains unchanged. No holdout or timing run
was used to select the trial.

The panel uses [the input cache plan](../input-cache/inputs.json) and
one greedy token per prompt. The prefix comparison covers only the first
mixer. The panel applies the new reduction throughout the stack. These
experiments cannot attribute any question change to a particular layer.
The next unchecked boundary in the first mixer is the low-rank down
projection and its split-K reduction.

## Reproduction

Run `bash check.sh` here for the archived comparisons. Each n (native)
or t (trial) text file starts with the gain check. Each subsequent line
gives the zero-based prompt index followed by three triplets in order
of embedding, expansion and normalization. Each triplet records affected
rows, differing 16-bit words and maximum unsigned code distance. The
suffix 2 denotes the synthetic set. The output digests include gain,
embedding, expansion and normalization in that order.
The delta files record prompt, position, group, channel and signed
difference in BF16 codes (native minus reference), without activations.

For a fresh run use CUDA 13 on the same GPU, set CUDA_HOME and make
nlohmann/json available to the native compiler. Supply the previously
verified local core directory, unmodified model path, matching layout
file and frozen development questions. Use the following command from
this directory.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$CORE" "$MODEL" "$LAYOUT" "$QUESTIONS"
```
