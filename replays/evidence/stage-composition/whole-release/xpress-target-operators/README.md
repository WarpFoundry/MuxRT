# XPress fused target checks

The qualified 4B BF16 package uses AxonMill's fused residual verifier. Switching its `ResidualTarget` to `native_ops=True` selects the package's alternative attention, cached rotary and activation implementations together. The MuxRT short replay stopped at output index 31 on GSM8K prompt 1. The frozen output is token 1077 and the alternative emitted 1156. The qualified target remains selected. This trial identifies the combination that diverged; it does not isolate the responsible operation.

A separate preliminary arm changed the generic target wrapper's `pad_verification` setting. Source inspection showed that this profile selects `fused_verifier`, whose transaction already uses fixed width and bypasses the generic tail branch. The experiment was stopped and its timings are excluded from feature comparisons.

[Target identity and first differing token](native-target.json)
