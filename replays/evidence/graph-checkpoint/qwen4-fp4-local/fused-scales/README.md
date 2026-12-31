# GB206 routed scale reads

[Page-edge replay](../route-boundaries/guards.md) tests accesses around these weight pointers with the four deployed functions.

**The direct W4A16 weight reads stay inside their own staging vectors.**
This narrows the [argument audit](../gb206-replay/operands.md) on the
verified local Flare core. It does not certify the two engines as
arithmetically equivalent.

The [unchanged scalar check](raw-scales.txt) still fails on all 30,720
activation reciprocals. All 30,720 weight multipliers match after the
packing adjustment. The [export path](../reference-repeat/weights.md)
passes input calibration to A4. The native W4A16 path likewise uses
BF16 input, reserving input gain for A4. There is no evidence here to
justify multiplying the native A16 activation by the stored reciprocal.

## Scope

The graph visitor checks the [same 715 pairs](calls.txt) across 19
graphs and matches the earlier operand report. Each fused call has
30 arguments. Parameters 10 and 11 contain pointers to the gate/up
and down weight multipliers and a signed 32-bit extent of 128. Parameter
15 also holds the first pointer. The four fused modules have no direct
constant-bank load overlapping the parameter 15 slot.

The checker reads the argument bank base (0x380) and parameter offsets
(0x88, 0x98 and 0xc0) from the CUDA ELF metadata. For each of the eight
weight read sites, it checks the extent comparison, invalid index selection,
negative index branch, four-byte address stride and scalar load. The
observed path rejects indices outside 0 through 127 before addressing
the vector. Relative to the start of staging the two half-open byte
ranges are [512,1024) and [1536,2048). Neither overlaps the two activation
vectors. The [load table](loads.txt) records function ID, zero-based
parameter, hexadecimal offsets of the extent load, branch, base load,
address calculation and scalar read, then element and byte counts.

This is a pattern check of eight read sites in pinned machine code.
It does not track aliases through unrelated pointer arguments or prove
all control flow, rounding or task accuracy. [Live bindings](../live-bindings/)
and [repeatability](../request-order/) remain separate checks.

## Reproduction

Use the previously verified local core with CUDA 13.1 binary utilities,
a C++17 compiler, nlohmann/json and libzstd. Set CUOBJDUMP and NVDISASM
if the tools are outside PATH. Run `bash check.sh "$CORE"` here. The script
checks input and module hashes before disassembly and never launches
the imported modules. For each module it rejects a doubled stride, a
changed comparison, a displaced extent and an invalid sentinel in copies
of the text listing. All extracted images and listings are temporary.

For the independent scalar comparison run the [original commands](../reference-repeat/weights.md#repeat-the-audit)
with the GB206 core and its [pinned inspection](../gb206-replay/preflight.json).
Keep its nonzero exit status separate from the read-site check.
