# Custom graph calls through the installed frontend pair

From AxonMill c308091, use the memory archives from the
[mixed run](../../pipeline-mixed/fixed.json). Extract both archives to
the same directory and point HOST at the installed bin/muxrt.

```sh
MUXRT_LOCAL_STORAGE=reference python3 -B -m tests.check_operator_import "$HOST"
```

The [result](results.json) records two calls in each source, nonempty
BF16 weights and matching package digests. A trusted offline provider
supplies both decompositions. Each frontend ran three 2 by 4 inputs on
CUDA in run and stream modes, with exact output equality to the reference.
The source graphs exercise the conversion protocol only. This check does
not measure engine speed or execute the original custom kernel.
