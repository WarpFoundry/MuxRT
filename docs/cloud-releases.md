# Deploying optimized releases

Use a trusted ABI 1 JSON package. The release publisher owns the index, artifact hashes, revisions and supported device profiles. MuxRT resolves the selected release and validates its files before launching a native target.

## Local native executables

A local deployment row can reference a package directory using `path`. Include muxrt_model.json and every declared file. A target names its native executable with `native_worker` or uses a registered device provider. Use `fallback_package` only for an independently verified native package. The host does not install model framework dependencies.

For a self-contained decoder see [the runtime guide](graph-runtime.md).
