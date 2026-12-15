# Prospective paired validation of 7c1fb019

Freeze the worker at SHA-256
`122d889f91a3a5fa00f696eb02a03bf14c6ff8cfd0bb2e623fab3d8dfe213a26`.
Starting at the hexadecimal revision prefix and advancing by two,
use the first pair of seeds producing 64 distinct prompts with no
overlap with the three prior panels. The first two candidates each
repeated one earlier prompt. Use 2082451485 and 2082451486, giving
schedule `503a1c9e036534b2290fcd836429fb1fd6628819213283c5e7138bb4acb5eb12`.

Run Qwen3-0.6B BF16, Qwen3-4B BF16 and Qwen3-4B NVFP4 in order.
Use the previous full BF16 and standard NVFP4 vLLM settings, default
MuxRT scheduling for 0.6B and mixed scheduling for both 4B profiles.
Keep 110 ms stagger, 64 tokens per response, the existing exact answer
scorer and the same paired rates as the third panel. Report mean
incoming TTFT, total prompt tokens over summed incoming TTFT and
ongoing decode tokens after the first over summed decode intervals.
Require strictly faster prefill and decode and no loss of correct
vLLM items. Report aggregate scores and individual gains and losses.
Do not tune the tested worker on these results.
