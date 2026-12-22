# Direct custom calls from Torch and ONNX

AxonMill 6e666bf and MuxRT on one RTX 5060 Ti, sm_120. The original
exports contain a custom call followed by a standard residual addition.
The Torch fixture supplies only schema and Meta information at export time.
The importer needs no source kernel or decomposition. The library is the
[existing ABI fixture](../../../../tests/fixtures/graph_operator/provider.cu).

* [Direct bindings](direct_calls.json) produced byte-identical packages
  across formats. Each ran nine requests covering rows 1 through 8, including
  a repeated size, and one to three iterations. Every result matched the
  PyTorch reference. A shape-compatible library operation returning wrong
  values failed the offline output check and left no deployment.
* [Decomposition first](dynamic_operator.json) ran the same examples against
  both standard graphs and both native replacements. Each native package
  matched the corresponding direct package including worker, operator library,
  weights and manifest. Source receipts are intentionally different.

This parameter-free BF16 fixture tests conversion and execution only.
It does not establish general speed, task quality or arbitrary operator support.

From the MuxRT root with the current graph builder installed beside HOST,
set AXONMILL to its checkout and WORK to an empty temporary directory.
Use absolute paths. Run with the Torch and ONNX build environment active.

> Historical example retired. See revision 795d1c3a for the original procedure.
