"""Bind the prepacked proposal head before the Qwen MTP runner warms its graphs."""

from .draft_projection.mtp_draft_vocab import load
from .qwen_prefill_worker import LayerPrefill


class ProjectedPrefill(LayerPrefill):
    def bind_stages(self, selected):
        prefill = {k: v for k, v in selected.items() if k != "decode"}
        if selected.get("decode") != {"proposal_head": "qwen35.int4-vocabulary"}:
            raise ValueError("unsupported MTP proposal head")
        if prefill:
            super().bind_stages(prefill)
        head = load(self.lm_head, self.projection_root, bits=4)
        self.draft_lm_head = head
        if self.draft_graph is not None:
            self.draft_graph.lm_head = head
        return selected


def bind(target, context, options):
    # The existing decoder builds the target verifier and draft chain. LOAD
    # binds the proposal projection before either path can capture or execute.
    runner = ProjectedPrefill(target, context, options)
    runner.group = options["layers_per_check"]
    runner.projection_root = context["root"] / "draft_projection"
    return runner
