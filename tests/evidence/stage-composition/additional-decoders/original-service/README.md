# Original batch-one decoder service panels

Each replay uses the frozen input IDs and compares every returned token ID with the archived MuxRT request. Throughput divides the total generated tokens by the sum of client request durations. Loading, warmup and unload fall outside that clock. These runs compare service revisions using the original packages. They do not isolate the effect of stage binding or measure accuracy against reference answers.

The two short DSpark panels use 14 prompts and five repeats each. The FP8 long panel uses 32 prompts and two repeats, a 256-token limit and both original stop IDs. DFlash uses its original 4B block-16 deployment and its separate mixed-domain affine deployment. The two historical DFlash files are preserved here from AxonMill. The summary gives the relative paths of all matched traces.
