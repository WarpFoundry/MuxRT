# Deploying optimized releases

An optimizer publishes an ABI 1 package with a named model, a JSON manifest, its implementation, weights and operators. Each target in the manifest identifies a device provider, required features and resource budgets. Include device-specific requirements such as CUDA compute capability or a required driver in the target; the publisher must declare the compatibility it has tested. The local device and package plugins interpret the target.

## Publish

Pass every variant that should appear in the new index. Serve the resulting directory using an HTTP(S) server accessible to the edge device. The configured index is a trusted code source. The index records the manifest and SHA-256 of each object. The publisher writes the index after populating its object directory.

```sh
python3 src/products/muxrt/tools/publish_index.py /srv/www/releases /packages/model-cuda-a /packages/model-cuda-b
```

## Run

Save a deployment such as the following. Use your release server URL. A model row can alternatively specify a local package using the existing `path` form. A fallback is opt-in. Prepare a standard checkpoint with the external model repository's `tools/prepare_transformers.py`; set `fallback_python` to the interpreter containing its dependencies.

```json
{
  "models": [
    {
      "model": "Qwen3.5-0.8B",
      "release_index": "https://models.example.org/releases/index.json",
      "device": "gpu",
      "task": "chat",
      "min_context": 256,
      "max_sessions": 1,
      "fallback_package": "/packages/hf-qwen",
      "fallback_python": "/opt/hf-worker/bin/python",
      "prewarm": false
    }
  ]
}
```

```sh
export MUXRT_CACHE="$HOME/.cache/muxrt"
target/release/muxrt run deployment.json < requests.jsonl
target/release/muxrt serve deployment.json /tmp/muxrt.sock
```

For a local package, each deployment row limits which device binders may construct a plan. An explicit queue invokes only that queue's binder. A device class allows the resolver to check compatible queues in the class before choosing a physical queue. Only workers used by the selected plans enter the deployment catalog.

Resolution runs once when opening the deployment. On-demand model launches in that service use its resolved plan. The object's digest is checked on first installation. Stop and reopen the deployment to resolve a new index. The shared service's models response reports each cloud plan's route and reason. Run `muxrt resolve deployment.json` to inspect the selected worker, revision, physical queue and `plans[].options.muxrt_resolution`. Direct SDK callers can use `muxrt::load_catalog(path)` and pass the selected plan ID and deployment parent directory to `Executor::load`.

### Local native executables

For a prepared local release use `{"models":[{"path":"model","device":"gpu","prewarm":false}]}`. Paths are relative to the deployment file. The Rust SDK and service take the model name from `muxrt_model.json`, hash the declared files and apply the indexed resolver’s placement, revision, profile and budget checks. An explicit model name must match the manifest. A row cannot combine `path` with `release_index`.

All local targets and profiles must declare a native executable for this route. An embedded Python manifest, a Python profile or an explicit `MUXRT_CATALOG_TOOL` or `MUXRT_CATALOG_ADAPTERS` keeps the local deployment on the catalog adapter. Device overrides and optional providers can have additional dependencies.

### Runtime dependencies

The Rust loader reads the version 1 release index and ABI 1 JSON manifest. Native CUDA executable targets and Intel NPU single compiled graphs can resolve, load and run on a host with no Python installation. Online lookup uses curl. Device inventory uses Linux procfs/sysfs, the CUDA driver tools or the installed Level Zero worker. Set `MUXRT_INTEL_NPU_WORKER` and, when needed, `MUXRT_INTEL_NPU_LIBRARY_PATH` for the Intel adapter. CUDA native workers bring the CUDA libraries and operator dependencies their package requires. The fixed CUDA adapter uses a private stream-ordered allocator and checks driver-reported process memory before readiness.

For a custom inventory, set `MUXRT_DEVICE_INVENTORY` to a trusted executable that prints the catalog's `devices` and `compute_devices` maps, plus `features`, `compute_probes` and `memory_probes` when applicable. Each queue names its provider and physical memory domains. Both the service and the direct SDK use that inventory. The publisher and Python catalog tool may run on a separate machine. The latter passes its plugin inventory to the same Rust selector and accepts `MUXRT_BIN` to locate the executable.

A trusted inventory executable may also emit `provider_overrides`, a map from a device provider ID to the absolute path of its Python device plugin. For example, `{"provider_overrides":{"intel-npu":"/opt/muxrt/devices/site-npu.py"}}` directs cloud targets for that provider to the site's binder. The host imports the selected file directly and checks its `PLUGIN_ID` and device ABI 1. When every requested provider has a recorded entry, binding skips the inventory scan. A stale registration that declares a different ID fails at binding. The direct SDK and service honor the selection for a local path, an indexed release and a deployment mixing the two. Local package resolution consumes the reported queues and probe commands. Site code supplies the binding and profiling hooks for the requested placements. Explicit catalog CLI device registration or disable flags select CLI discovery for that invocation. The Python catalog supplies the same binding when invoked with `--device-plugin`. Packaged native workers with no provider-specific options continue to load directly.

The optional Python adapter handles Transformers packages, legacy local-directory deployments and extended provider bindings such as model-callable Intel graph collections. Install the adapter tools together and set `MUXRT_CATALOG_TOOL` to the installed `catalog.py` when running outside the source checkout. `MUXRT_MODEL_PYTHON` selects a Python model worker interpreter, and `fallback_python` overrides it for the configured fallback.

## Selection and failure behavior

- Selection filters by logical model, requested device, target capabilities and optional task, context, session count or quality floor. A quality filter uses the manifest's `suite` and `score`. A SHA-256 `revision` pin requires the exact optimized release. When the device inventory includes capacities, both optimized and fallback targets must fit each physical memory domain before ranking. The resolver uses the requested session count and the same fixed peak as startup, including load workspace. This per-plan check does not reserve memory. Co-residency, current free memory and outstanding grants still constrain launch. Eligible targets rank by declared `step_ms`, missing download bytes, publisher order and plan ID. If independent winners exceed a shared domain budget, the [joint selector](lightweight-model-deployment.md#execution-plan-selection-in-the-native-host) checks combinations of eligible targets. A fallback is considered only on an individual resolution miss. The installer obtains only the selected plan's release files.
- Set top-level `"offline": true` to skip network lookup. If the index host is unreachable, automatic selection can also use cached metadata and complete object sets. A previously indexed release that is still installed can remain eligible after an index refresh. A shared absolute `MUXRT_CACHE` keeps prepared catalogs and services on the same object store.
- A miss invokes a configured compatible fallback. A missing device, HTTP error response, invalid index, digest failure, worker failure or insufficient admission capacity is reported at the corresponding stage. Running out of memory never selects another implementation automatically.
- The tested Transformers fallback provides greedy text generation on CUDA, one live session per model, tokenizer chat templates and cooperative prefill/decode. Optional sgl-kernel acceleration lives in the external model package. The tested API is local inference and a fixed GPU memory grant. FlashInfer and end-to-end performance parity remain unverified.


## Hardware replay

A cold deployment installed the original ABI 1 packages from a loopback HTTP publisher. An RTX 5060 Ti ran the packed projection and an Intel AI Boost NPU ran a compiled digit classifier in the same service. A competing fixed CUDA start received a capacity rejection. Both workers kept their PIDs and served another request. After explicit unload, an independent Rust SDK process loaded each model from its cache with networking disabled. The recorded logits, pool receipts, package sizes and first-request times are in the [hardware acceptance record](../replays/evidence/native-cloud-deployment.json).

To repeat the selection regression without accelerator hardware, run the following from the checkout. The test publishes an index, exercises the native CLI with a restricted executable search path, and checks that the catalog tool selects the same revision.

```sh
cargo build --release -p muxrt
python3 -m replays.integration.release_index
```

For a prepared native deployment on hardware, keep `MUXRT_CACHE` constant for the service and the SDK. Use `muxrt serve deployment.json mux.sock` for the first request. Stop the service and set `"offline": true` in a copy of the deployment. The SDK example accepts a selected plan ID from `muxrt resolve` and a JSONL request.

```sh
cargo build --release --example stream_input
target/release/examples/stream_input offline.json "$PLAN_ID" < request.jsonl
```
