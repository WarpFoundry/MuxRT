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

## Candidate metadata only

The following positive controls were resolved from upstream configuration
files only. They have no MuxRT implementation in this release and no
performance result. The designated workloads remain unchanged.

* [SANA 600M at 512 pixels](sana.json) selects the same native SanaPipeline
  in both modes. Its model index specifies a DPM solver. Any new comparison
  needs an agreed sampling schedule and matching latent fixtures.
* [MiniCPM-o 4.5](minicpm.json) registers a separate text output variant.
  Concurrent BF16 residency of the language model and both input encoders
  exceeds 16 GiB even without speech synthesis. From the pinned config,
  count the language projections, untied embeddings, vision and audio
  projections below. This excludes biases, norms, KV pages and scratch space.
  Sequential loading or quantization would require a separate comparison.

```python
language = 36 * (2*4096*128*(32+8) + 3*4096*12288) + 2*4096*151748
vision = 27 * (4*1152**2 + 2*1152*4304)
audio = 24 * (4*1024**2 + 2*1024*4096)
print(2 * (language + vision + audio) / 2**30)  # 16.58 GiB
```

To reproduce the registry checks, fetch only the configuration files into
a temporary directory. Neither command can establish GPU feasibility.

```sh
tmp=$(mktemp -d)
mini=MiniCPM-o-4_5
sana=Sana_600M_512px_diffusers
mkdir "$tmp/$mini"
curl -fsSL "https://huggingface.co/openbmb/$mini/resolve/fb09628e98b1f55d8d5b863e0eccfcdd11bff499/config.json" -o "$tmp/$mini/config.json"
for file in model_index.json text_encoder/config.json tokenizer/tokenizer_config.json transformer/config.json vae/config.json scheduler/scheduler_config.json; do
  mkdir -p "$(dirname "$tmp/$sana/$file")"
  curl -fsSL "https://huggingface.co/Efficient-Large-Model/$sana/resolve/83d7a190bfd1fd070570a793d2dab5c7a3231b9d/$file" -o "$tmp/$sana/$file"
done
.venv-omni/bin/python "$test" omni "$tmp/$mini"
.venv-diffusion/bin/python "$test" diffusion "$tmp/$sana"
```
