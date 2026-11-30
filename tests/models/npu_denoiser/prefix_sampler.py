"""Regression model with two recurrent buffers and caller-selected compiled steps."""

from array import array

from runtime.buffer_prefix import BufferPrefixPool


class Sampler(BufferPrefixPool):
    def __init__(self, context):
        super().__init__(2 << 20, "trajectory")
        self.graphs = context["provider"]["graphs"]

    def open(self, task, data):
        latents = [array("f", row) for row in data["noise"]]
        stages = tuple(data["stages"])
        if len(latents) != 2 or any(len(row) != 2 for row in latents) or not stages:
            raise ValueError("expected two coordinate pairs and at least one stage")
        if any(stage not in self.graphs for stage in stages):
            raise ValueError("schedule contains an unknown graph")
        # The first key binds the seed and task. Each later element selects a transition.
        keys = ((task, *(row.tobytes() for row in latents), stages[0]), *stages[1:])
        scope = data.get("prefix_share_scope")
        match = self.restore_into(scope, keys, latents, limit=len(stages) - 1)
        return {
            "latents": latents,
            "stages": stages,
            "keys": keys,
            "at": match["restored_units"],
            "scope": scope,
            "match": match,
        }

    def step(self, state):
        index = state["at"]
        parts = state["latents"]
        graph = self.graphs[state["stages"][index]]
        for latent in parts:
            graph({"latent": latent}, outputs={"updated": latent})
        state["at"] = index + 1
        result = {"phase": "denoise", "work": {"unit": "stage", "count": 1}}
        if "match" in state:
            result["telemetry"] = {"prefix_lookup": state.pop("match")}
        if state["at"] == len(state["keys"]):
            result["output"] = [part.tolist() for part in parts]
        else:
            self.publish(state["scope"], state["keys"][: state["at"]], parts)
        return result


load = Sampler
