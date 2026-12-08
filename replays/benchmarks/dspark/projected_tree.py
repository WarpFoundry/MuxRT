"""Optional package provider for batch-one Markov selection on a serial CUDA worker."""

import torch


class ProjectedTree:
    def __init__(self, draft, selector):
        self.project = draft.compute_logits
        self.selector = selector
        self.graph = None

    def __call__(self, logits, previous, hidden):
        return self.selector(logits, previous, hidden)

    def top_two(self, logits, previous):
        return self.selector.top_two(logits, previous)

    def _run(self, hidden, previous):
        logits = self.project(hidden)
        return logits, self.top_two(logits, previous)

    def project_top_two(self, hidden, previous):
        # One immutable worker profile captures one proposal shape. Other shapes run eagerly.
        if not hidden.is_cuda:
            return self._run(hidden, previous)
        if self.graph is None:
            self.hidden = hidden.contiguous().clone()
            self.previous = previous.contiguous().clone()
            stream = torch.cuda.Stream(device=hidden.device)
            caller = torch.cuda.current_stream(hidden.device)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                self.logits, self.tokens = self._run(self.hidden, self.previous)
            caller.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.logits.copy_(self.project(self.hidden))
                self.selector.top_two_into(self.logits, self.previous, self.tokens)
            self.graph = graph
        if hidden.shape != self.hidden.shape or previous.shape != self.previous.shape:
            return self._run(hidden, previous)
        self.hidden.copy_(hidden)
        self.previous.copy_(previous)
        self.graph.replay()
        return self.logits, self.tokens
