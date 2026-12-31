# Routed expert cache audit

Run `bash extensions/mixed-moe/check-bindings.sh MODEL LAYOUT` from the repository root with the original checkpoint and the frozen AxonMill layout. The script verifies both inputs before and after the run and checks the generated plugin descriptor against [mapped promotions](../mapped-promotion/native.sha256).

On the RTX 5060 Ti, reverse expert order in each layer forced provisional GPU placements to change without sampling evaluation prompts. After batched acquisition, the audit copied every packed weight and block scale back from the device and compared it byte for byte with its named source. It also checked shape, encoding, FP32 global multiplier and FP32 reciprocal input scale on each descriptor. Four negative controls changed one floating-point step in each scalar separately or substituted the up projection's weight or block scales for the gate's.

The [result](report.json) covers 6,320 resident and 3,920 restored experts across 40 layers. All 30,720 projections matched, including 18,119,393,280 packed bytes. The scalar checks are separate from this byte count.

Coverage ends at the MuxRT cache boundary. Kernel arithmetic, [Flare calibration](../gb206-replay/) and generated answer quality remain separate checks.
