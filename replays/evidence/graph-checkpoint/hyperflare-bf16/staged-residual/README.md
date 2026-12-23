# Wide residual prefill on RTX 5060 Ti

On December 23, 2026 we ran the default multi-architecture hybrid worker
from 6bb0dfb1 in the d27ac834 Linux host. Both hybrid plugin entries used
the same replacement binary. We kept the original [sequential protocol](../rebuilt-cores/)
and both sets of saved Hyperflare 0.7.8 results. Only MuxRT was rerun.
The two rounds each use eight measured requests per length after warmup.

| Qwen3.5 | 512-token first, previous MuxRT (ms) | Updated MuxRT (ms) | Rebuilt Hyperflare (ms) | Latency checks passed vs rebuilt | Correct out of 384, MuxRT / rebuilt |
|---|---:|---:|---:|---:|---:|
| 2B | 36.13–36.74 | 36.12–36.21 | 36.61–37.12 | 12/12 | 131 / 130 |
| 4B | 84.52–84.72 | 83.12–83.16 | 84.47–84.83 | 12/12 | 185 / 188 |

The 4B path stages wide rows. The 2B control kept the existing reduction.
Both sizes passed all latency checks against the older baseline as well.
These measurements apply to this GPU and panel. They do not establish
performance on arbitrary lengths, concurrent requests or other hardware.

Run `bash recheck.sh` here. It compares all 384 forward/reverse answers
and scores plus both sets of 30 generations and log probabilities against
prior MuxRT captures at each size. The 0.8B run is an output control.
Its paired performance measurement remains [here](../paired-candidate/).
The script regenerates both reports from the saved streams and then
returns the release verdict. Exit 1 is expected after printing false.
MuxRT still loses two and three answers against the rebuilt peer, and
three and four across the union of both peer builds. Peer scores also
vary across repeats.
