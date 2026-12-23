# Choosing a model

Use the [packaged support matrix](graph-runtime.md#supported-models) for exact
model IDs. Release notes are generated from that table.

| Goal | Tested path |
|---|---|
| Reproduce the paired comparison | Qwen3.5-0.8B on the recorded GPU and plan |
| Compare direct and offline loading | Qwen3.5 text checkpoints at 0.8B, 2B and 4B |
| Try a different family | Direct loading for the listed Qwen3, SmolLM2 Instruct and Llama 3.2 Instruct variants |

A chat smoke test checks that a prompt produces text. Session tests exercise
state reuse. Neither measures accuracy against another engine. See
[benchmarks](benchmarks.md) before selecting a model on performance grounds.
