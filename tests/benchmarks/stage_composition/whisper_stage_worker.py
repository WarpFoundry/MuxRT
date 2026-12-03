"""Whisper regression package selecting encoder and greedy-decoder providers at load."""

from worker import load, serve


def load_staged(plan):
    backend = load(plan)
    model = backend.model

    encoders = {"whisper.audio": type(model).encode}

    def bind_stages(selected):
        applied = {}
        for stage, slots in selected.items():
            for slot, provider in slots.items():
                if (stage, slot) == ("encode", "forward"):
                    # Keep the package's complete encoder as one callable.
                    model.encode = encoders[provider].__get__(model)
                elif (stage, slot, provider) == (
                    "decode",
                    "selection",
                    "whisper.greedy.cuda",
                ):
                    # Advanced indexing accepts device indices. Materializing them
                    # once removes a host-to-device copy from each decode iteration.
                    for name in ("suppress_tokens", "begin_suppress_tokens"):
                        model.gen[name] = backend.torch.tensor(
                            model.gen[name], dtype=backend.torch.long, device="cuda"
                        )
                else:
                    raise ValueError(
                        f"unsupported Whisper stage provider {stage}.{slot}: {provider}"
                    )
                applied.setdefault(stage, {})[slot] = provider
        return applied

    backend.bind_stages = bind_stages
    return backend


if __name__ == "__main__":
    serve(load_staged)
