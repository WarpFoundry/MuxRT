"""Adapter for the DFlash implementation shipped with the local Qwen3.5 model."""
import json

import torch


class DFlash:
    def __init__(self, model, recipe, package_root):
        from benchmark import timed_trial

        self.model = model
        self.recipe = recipe
        self.package_root = package_root
        self.run_trial = timed_trial

    @torch.inference_mode()
    def generate(self, ids):
        return self.run_trial(
            torch, self.model, ids, ids.shape[1], 128, self.recipe["decode_mode"],
            "greedy", self.recipe["draft_tokens"], stop_ids={248046},
        )

    @torch.inference_mode()
    def warmup(self, config):
        case = json.loads((self.package_root / config["case_file"]).read_text())
        ids = torch.tensor([case["ids"]], dtype=torch.long, device="cuda")
        _, generated, stats = self.generate(ids)
        torch.cuda.synchronize()
        rounds = stats["verification_calls"]
        neural_rounds = rounds - stats["lookup_packets"]
        if not self.recipe["graph_verify"] or not self.recipe["graph_draft"]:
            raise ValueError("this DFlash probe requires the graph verification and draft paths")
        if not self.model.spec_graphs or neural_rounds < 1 or stats["draft_proposed"] < 1:
            raise ValueError("warmup did not exercise graph replay with neural proposals")
        if generated != case["expected_ids"]:
            raise ValueError("warmup tokens differ from the reference generation")
        return {"ready": True, "proposal_tokens": stats["draft_proposed"],
                "verification_rounds": rounds, "neural_rounds": neural_rounds,
                "input_tokens": ids.shape[1], "output_tokens": len(generated)}
