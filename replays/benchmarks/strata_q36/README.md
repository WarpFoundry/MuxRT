# strata-q36 step program (E1)

`q36.py` drives the program produced by the historical Strata adapter through the CUDA step worker (`step_so_worker`). It produces the E1 evidence in [`replays/evidence/strata-q36`](../../evidence/strata-q36/README.md). Standalone Strata is the baseline: the same engine binary that the builder wraps, run on its own.

## Restore the historical adapter

This whole-engine adapter was retired from MuxRT. It is only needed to
rebuild the E1 fixture. From the repository root with full Git history,
extract the original sources into a temporary directory.

```sh
scratch=$(mktemp -d)
git archive bc315e01f67c9db77e622e8808af141cf116fa1c builders/strata-q36 | tar -x -C "$scratch"
adapter="$scratch/builders/strata-q36"
export MUXRT_INCLUDE="$PWD/src/platform/native/include"
cat "$adapter/README.md"
```

Use `"$adapter/build.sh"` in place of the original build command. Set
`OUT` outside the scratch directory and remove the scratch directory after
the last build. The current Torch and ONNX workflows do not use Strata.

## Replay

Every path, the GPU and the memory grant are arguments. The worker options shared by `generate`, `bench`, `switch` and `budget` are:

- `--worker`: the `step_so_worker` executable.
- `--program`: the directory holding `program.json` and the library.
- `--model`: the model file.
- `--peak-mib`: the fixed-pool peak. It decides how many experts the engine places on the GPU.
- `--outside-mib`: device memory used outside the pool. The default is 512.
- `--gpu` or `--domain`: the GPU. `--gpu` is an `nvidia-smi` index; `--domain` is an explicit `cuda:<uuid>`.

`--out` also writes the JSON report to a file.

```sh
W="--worker step_so_worker --program out --model model.gguf --peak-mib 15330"
```

## Logits against Strata

Dump Strata's full logits with `strata-q36 --tokens IDS --n N --dump-full-logits base.f32`. Run the same request through the step program and compare the two dumps:

```sh
python3 replays/benchmarks/strata_q36/q36.py generate $W --tokens 9707,11,1879,0,358,1079 \
  --max-tokens 64 --dump new.f32
python3 replays/benchmarks/strata_q36/q36.py kl base.f32 new.f32 --vocab 248320 --identical
```

`kl` reports these figures:

- the mean and maximum KL(base‖new) in nats;
- the top-1 match rate and the first position whose top-1 token differs;
- the largest absolute logit difference;
- whether the two dumps are byte-identical.

`--identical`, `--max-kl` and `--min-top1` turn the figures into an exit status.

## Throughput

```sh
python3 replays/benchmarks/strata_q36/q36.py prompt --n 512 --out pp512.txt
python3 replays/benchmarks/strata_q36/q36.py bench $W --tokens pp512.txt --tg 128 --reps 3
```

`prompt` writes the same synthetic prompt as Strata's `--bench-pp` (`std::mt19937` seeded with 1234), so `bench` can be compared with `strata-q36 --bench-pp 512 --bench-tg 128`. Alternate the two runs so that both see the same thermal and page-cache state.

## Switching requests

```sh
python3 replays/benchmarks/strata_q36/q36.py switch $W --a 9707,11,1879,0,358,1079 \
  --b "$(python3 replays/benchmarks/strata_q36/q36.py prompt --n 48 --seed 7)" --max-tokens 64 --dump-dir switch
```

`switch` runs four requests:

1. A, in a freshly loaded worker.
2. B, in the same worker.
3. A again, in the same worker.
4. A once more, after an unload and a reload.

A after the reload must be byte-identical to the first A. A after B must keep every top-1 token. It need not be byte-identical, because the engine's hybrid expert cache moves experts between GPU and host according to routing counts that it keeps across requests.

## Latency during a build

```sh
python3 replays/benchmarks/strata_q36/q36.py budget $W --tokens 9707,11,1879,0,358,1079 \
  --max-tokens 128 --requests 3 --build-log build.log --max-tpot-change 0.02 -- \
  env STRATA_SRC=... STRATA_BUILD=... OUT=/tmp/q36-out "$adapter/build.sh"
```

`budget` serves the same request repeatedly in three phases:

- `--requests` times before the build;
- continuously while the build command runs;
- `--requests` times after the build.

It reports the per-token decode and prefill latency of each phase, and the change in mean decode latency during the build. The exit status is 1 when the build fails or when decode slows by more than `--max-tpot-change`. Point `OUT` at a scratch directory, not at the program being served.

`test_q36.py` covers the prompt generator, the latency summary and the logits comparison. It needs NumPy, but no GPU:

```sh
python3 -m unittest replays.benchmarks.strata_q36.test_q36
```
