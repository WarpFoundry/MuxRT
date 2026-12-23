# Portable optimizer replay

The [fixed](fixed.json) and [adaptive](adaptive.json) reports use the
same archives, exports and optimizer executable. Follow the
[offline comparison](../../../docs/native-comparison.md#offline-search-control)
to replay. The build used GNU env, Python 3.12 and AxonMill 9604be0.
Both Torch captures were migrated with upgrade_torch before either run.

The [alternate decoder replay](alternate.json) uses the same installed
host and original graph files. For this check unpack both archives,
run the fixed decoder-v1 command with the ONNX graph and copy the resulting
prefix-plan.json to plan.json beside the following executable. Run the
[decoder replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#安装目录联合检查) with
OPTIMIZER pointing to this script.

```sh
#!/bin/sh
set -eu
test "$1" = decoder-v1 && test "$2" = --muxrt && test "$4" = --graph && test "$6" = --output || exit 2
plan=$(dirname "$0")/plan.json
"$3" import --graph "$5" "$7" --plan "$plan"
cp "$plan" "$7/prefix-plan.json"
```

The plan digest is recorded separately from the executable digest.
After excluding the mixed-service rows and the changed producer hash,
the isolated decoder reports match for both formats. This tests plan
reuse across producers. It does not measure throughput or independently
derive the frozen plan.
