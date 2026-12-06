from array import array
from struct import Struct


class State:
    def __init__(self, noise, guided, index=0):
        self.latent = array("f", noise)
        self.guided = guided
        self.index = index

    def append(self, chunk):
        shift = chunk["data"]["offset"]
        self.latent = array(
            "f", (x + y for x, y in zip(self.latent, shift, strict=True))
        )
        self.guided = not chunk["end"]


class Sampler:
    checkpoint_format = "ddim-xy-f32-v1"
    payload = Struct("<B?2f")

    def __init__(self, context):
        self.graphs = context["provider"]["graphs"]
        self.load_report = {"npu_graph_storage": context["provider"]["storage"]}
        self.device = context["device"]
        self.stages = context.get("stage_providers", {})

    def graph_at(self, index):
        return self.graphs[str(index)]

    def bind_stages(self, selected):
        expected = {"denoise": {"step": "compiled-ddim"}}
        turn = self.stages.get("denoise", {}).get("turn")
        if turn is not None:
            expected["denoise"]["turn"] = selected["denoise"]["turn"]
        if selected != expected:
            raise ValueError("unsupported NPU denoising stage")
        ordered = tuple(self.graph_at(i) for i in range(len(self.graphs)))
        self.graph_at = ordered.__getitem__
        if turn is not None:
            self.step = self.step_with_budget = turn(self.step, phase="denoise", max_steps=len(ordered))
        return expected

    def open(self, task, data):
        return State(data["noise"], task == "guided-latent")

    def step(self, state):
        index = state.index
        inputs = {"latent": state.latent}
        outputs = {"updated": state.latent}
        self.graph_at(index)(inputs, outputs=outputs)
        state.index += 1
        row = dict(
            phase="denoise",
            work={"unit": "noise_steps", "count": 1},
            telemetry={"noise_step": index},
        )
        if state.index == len(self.graphs):
            row["output"] = dict(
                latent=state.latent.tolist(), device=self.device, hidden_channels=2
            )
        else:
            row["next_phase"] = "denoise"
            if state.guided:
                row["input_boundary"] = {
                    "update": {"completed_noise_steps": state.index}
                }
        return row

    def next_work_mib(self, state):
        graph = self.graph_at(state.index)
        size = graph.staging_bytes({"latent": state.latent}, outputs={"updated": state.latent})
        return {"cpu:0": 1 + (size + 1048575) // 1048576}

    def checkpoint_size(self, state):
        return self.payload.size

    def write_checkpoint(self, state, stream):
        stream.write(self.payload.pack(state.index, state.guided, *state.latent))

    def read_checkpoint(self, task, stream):
        index, guided, x, y = self.payload.unpack(stream.read(self.payload.size))
        if not 0 < index < len(self.graphs) or (guided and task != "guided-latent"):
            raise ValueError("invalid denoising checkpoint")
        return State([x, y], guided, index)


def load_model(context):
    if "provider" in context:
        return Sampler(context)
    from .cuda_model import load_model as load_cuda

    return load_cuda(context)
