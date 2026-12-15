# Native comparison protocol

Use one RTX 5060 Ti 16 GB. Record software versions, GPU and driver, model
revision, input hashes, prompts, settings and precision. Use identical
weights (document any layout conversions), input bytes and batch size one.
Disable cross-request response and prefix caches. Use greedy decoding.
Freeze the actual fixture list before timing either implementation.

Record the SGLang revision, entry point and actual execution backend.
Confirm both sides can execute the same checkpoint and workload before
timing. Document fallback paths explicitly. If a matching comparison is
unavailable, mark it pending. Standalone Transformers and Diffusers runs
remain useful for numerical regression only.

| Workload and baseline | Primary resident metric, lower wins | Quality gate |
| --- | --- | --- |
| Qwen3-0.6B BF16, vLLM | Wall time for 128 generated tokens with EOS ignored after a 256-token prompt | In a separate greedy run with EOS enabled, exact normalized short answers on five factual or arithmetic prompts |
| Qwen2.5-Omni-3B Thinker BF16, SGLang-Omni | Wall time for 32 generated tokens with EOS ignored on a paired 112×112 image and four seconds of audio | Correct red and blue identification, JFK transcript word error rate at most 10% excluding framing, both colour and speech identified on joint input |
| Stable Diffusion 1.5 FP16, SGLang Diffusion | Wall time from prompt to host RGB, 512×512, 20 DDIM steps, eta zero, CFG 7.5, empty negative prompt | Identical initial latent per pair, RGB PSNR at least 20 dB and SSIM at least 0.85 on each of three distinct prompts, inspect both outputs for prompt adherence |
| Whisper-tiny FP16, faster-whisper | Wall time to complete transcription of a fixed English audio clip, beam one, VAD off, no timestamps | English word error rate at most 10% on the JFK recording and no more than two percentage points above baseline |

Start resident timing with decoded media in memory before tokenization
or feature extraction. Stop after synchronized host output. Include
detokenization and fully consume lazy iterators. Exclude file I/O for both.
Measure process launch through first usable result separately with local
weights and warm filesystem cache. Run at least five independent pairs
alternating order, with one untimed warm-up after first result and three
resident requests per process. Keep the median of those three per process.
Use 1 minus the ratio of native to baseline medians across pairs. Report
each pair, failures, cold latency, resident latency, completed units per
second and peak GPU memory including child processes with sampling interval.
Record all regressions. Launch time cannot qualify a resident win.
