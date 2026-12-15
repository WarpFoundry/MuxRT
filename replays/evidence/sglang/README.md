# Native SGLang compatibility checks

These are offline registry lookups. No inference or speed comparison was
performed. The [acceptance protocol](../../../docs/native-comparison.md)
still requires identical checkpoints and five pairs on the target GPU.

| Task | Installed distribution | Requested entry | Positive control | Outcome |
| --- | --- | --- | --- | --- |
| [Omni](omni.json) | sglang-omni 0.2.0 with sglang 0.5.22 | Qwen2_5OmniModel | Qwen3OmniMoeForConditionalGeneration | No pipeline config for the requested architecture |
| [Image](diffusion.json) | sglang 1.0.0 | StableDiffusionPipeline | StableDiffusion3Pipeline | No native entry for SD 1.5 |

The Omni registry includes architecture aliases. The AuK reference
encoder uses the Qwen2.5 Thinker internally but does not serve the
requested image and speech to text task. The SD directory also lacks
feature_extractor and safety_checker listed in its model index. This
prevents automatic loading independently of the missing native entry.
The probe tests the class directly before running the model resolver.
No model index or local weights were changed.

Use separate Python 3.12 environments for the two SGLang versions.
The recorded probes used external Python environments with Torch 2.14.0
and Transformers 5.19.0 for registry inspection. This does not validate
binary compatibility for CUDA serving. For a clean installation use the
dependencies pinned by the corresponding upstream package.

```sh
test=replays/benchmarks/native_stock/sglang_probe.py
uv venv --python 3.12 .venv-omni
uv pip install --python .venv-omni/bin/python sglang-omni==0.2.0
.venv-omni/bin/python "$test" omni ~/models/Qwen2.5-Omni-3B
uv venv --python 3.12 .venv-diffusion
uv pip install --python .venv-diffusion/bin/python 'sglang[diffusion]==1.0.0'
.venv-diffusion/bin/python "$test" diffusion ~/models/stable-diffusion-v1-5
```

Exit 0 means native resolution succeeded, 2 means unavailable and 1 means
the probe failed, including a missing control. Check stderr for skipped
module imports before interpreting a missing entry. No modules were
skipped on the recorded runs.
