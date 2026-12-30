# First request with an empty MuxRT cache

The nine original shards total about 32 GiB on a machine with 30 GiB of
system RAM. The Rust host checks pinned files before invoking the worker,
then verifies local reference files before publishing a new cached release.
The [trial](parallel.patch.gz) grouped independent files of at least 16 MiB
into batches of up to four concurrent readers in both places. It also
changed the import read buffer from 1 MiB to 64 KiB. All digests remained
mandatory. The trial was dropped because initial request latency increased
in both pairs. No change to the production loading policy follows.

| Fresh deployment in execution order | Import seconds | First request TTFT seconds |
|---|---:|---:|
| c1, control | 41.08 | 75.78 |
| v1, parallel | 81.50 | 83.90 |
| v2, parallel | 30.26 | 119.98 |
| c2, control | 45.02 | 85.55 |

Each run used an empty application cache. The OS page cache was left
alone and other disk activity was uncontrolled. These are first-use
times including worker initialization. They do not measure warm prefill.
The import interval is elapsed wall time around the import command.
The first-token interval comes from the first 16-token warmup request
to the local service. It excludes import and any work before that request.

To reproduce, build 5a255a09 with `cargo build --locked --release -p muxrt
--features native-chat --bin muxrt`. Apply the decompressed patch only to
the trial checkout. Use the [same worker and A16 plan](../routed-batches/),
a distinct MUXRT_CACHE per run, reference storage and a new deployment.
Import with context 2048 and one session. Run `q4-speed muxrt 0 "$HOST"
"$DEPLOY"` for each deployment. Run `bash check.sh` here to cross-check
reported first-request intervals and replay all 576 IDs and scores
against the earlier grouped run. Import times are recorded separately.
