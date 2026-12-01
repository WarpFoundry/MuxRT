# Deploying optimized releases

An optimizer publishes an ABI 1 package with a named model, a JSON manifest, its implementation, weights and operators. Each target in the manifest identifies a device provider, required features and resource budgets. Include device-specific requirements such as CUDA compute capability or a required driver in the target; the publisher must declare the compatibility it has tested. The local device and package plugins interpret the target.

## Publish

Pass every variant that should appear in the new index. Serve the resulting directory using an HTTP(S) server accessible to the edge device. The configured index is a trusted code source. The index records the manifest and SHA-256 of each object. The publisher writes the index after populating its object directory.

```sh
python3 tools/publish_index.py /srv/www/releases /packages/model-cuda-a /packages/model-cuda-b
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

Resolution runs once when opening the deployment. On-demand model launches in that service use its resolved plan. The object's digest is checked on first installation. Stop and reopen the deployment to resolve a new index. The shared service's models response reports each cloud plan's route and reason. To inspect an explicit catalog, run `python3 tools/catalog.py --deployment deployment.json` and inspect `release_resolution`. Direct SDK callers can use `muxrt::load_catalog(path)` and pass the selected plan ID and deployment parent directory to `Executor::load`.

The source checkout locates its catalog resolver under `tools/`. For an installed binary or an embedded SDK application, set `MUXRT_CATALOG_TOOL` to the installed executable resolver. This version uses Python 3 for resolving a deployment and for the bundled live device probes. A prepared catalog continues to use its declared probes and workers. `MUXRT_MODEL_PYTHON` selects the default interpreter for Python models. A fallback-specific interpreter applies only to that model.

## Selection and failure behavior

- Selection filters by logical model, requested device, target capabilities and optional task, context, session count or quality floor. A quality filter uses the manifest's `suite` and `score`. A SHA-256 `revision` pin requires the exact optimized release. Eligible targets rank by declared `step_ms`, missing download bytes, publisher order and plan ID. The installer obtains only the selected plan's release files.
- Set top-level `"offline": true` to skip network lookup. If the index host is unreachable, automatic selection can also use cached metadata and complete object sets. A previously indexed release that is still installed can remain eligible after an index refresh. A shared absolute `MUXRT_CACHE` keeps prepared catalogs and services on the same object store.
- A miss invokes a configured compatible fallback. A missing device, HTTP error response, invalid index, digest failure, worker failure or insufficient admission capacity is reported at the corresponding stage. Running out of memory never selects another implementation automatically.
- The tested Transformers fallback provides greedy text generation on CUDA, one live session per model, tokenizer chat templates and cooperative prefill/decode. Optional sgl-kernel acceleration lives in the external model package. The tested API is local inference and a fixed GPU memory grant. FlashInfer, performance parity and a Python-free automatic resolver remain future work.
