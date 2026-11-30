"""The target owns verification, rollback and the committed generation prefix."""

import importlib.util
from pathlib import Path
from time import perf_counter


class Verifier:
    def __init__(self, config):
        spec = importlib.util.spec_from_file_location(
            "muxrt_draft_plugin", config["path"]
        )
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        self.draft = plugin.Draft(config)
        self.proposed = 0
        self.accepted = 0

    def advance(self, worker, session, word):
        # The caller has committed word to out, but its state still ends before word.
        history = session["ids"] + session["out"]
        remaining = session["limit"] - len(session["out"])
        if worker.device == "cuda":
            free = worker.torch.cuda.mem_get_info()[0] // 1048576
        else:
            with Path("/proc/meminfo").open() as f:
                free = next(
                    int(l.split()[1]) // 1024
                    for l in f
                    if l.startswith("MemAvailable:")
                )
        start = perf_counter()
        budget = min(remaining, worker.plan["chunk"] - 1)
        guesses = list(self.draft.propose(history, budget, free, len(worker.sessions)))[
            :budget
        ]
        for i, g in enumerate(guesses):
            if g in worker.stop_ids:
                guesses = guesses[:i]
                break
        draft_s = perf_counter() - start
        if not guesses:
            return 0, False
        start = perf_counter()
        h, state = worker.graph.forward([word, *guesses], session["state"])
        top = worker.graph.weights.vocabulary(h).argmax(-1).tolist()
        accepted = next((i for i, g in enumerate(guesses) if g != top[i]), len(guesses))
        if accepted < len(guesses):
            _, state = worker.graph.forward(
                [word, *guesses[:accepted]], session["state"]
            )
        if worker.device == "cuda":
            worker.torch.cuda.synchronize()
        self.draft.feedback(len(guesses), accepted, draft_s, perf_counter() - start)
        self.proposed += len(guesses)
        self.accepted += accepted
        session.update(state=state, next=top[accepted])
        session["out"].extend(guesses[:accepted])
        return accepted, True
