"""Optional prompt lookup drafter. It never reads or mutates the target session."""


class Draft:
    def __init__(self, options):
        self.maximum = min(16, max(0, options.get("max_tokens", 4)))
        self.width = options.get("ngram", 3)
        if self.width < 1:
            raise ValueError("ngram must be positive")
        self.minimum_mib = options.get("min_free_mib", 256)
        self.acceptance = 1.0
        self.verification = 0.0
        self.calls = 0

    def propose(self, history, limit, free_mib, sessions):
        if free_mib < self.minimum_mib or limit < 1:
            return []
        self.calls += 1
        # Periodic exploration allows recovery after the model or workload changes.
        if self.calls % 8 and (self.acceptance < 0.2 or self.verification > 0.2):
            return []
        count = min(
            limit,
            max(1, round(self.maximum * self.acceptance / max(sessions, 1))),
            self.maximum,
        )
        key = history[-self.width :]
        for start in range(len(history) - self.width - 1, -1, -1):
            if history[start : start + self.width] == key:
                return history[start + self.width : start + self.width + count]
        return []

    def feedback(self, proposed, accepted, draft_s, verify_s):
        self.acceptance = 0.8 * self.acceptance + 0.2 * accepted / proposed
        self.verification = 0.8 * self.verification + 0.2 * (draft_s + verify_s) / (
            accepted + 1
        )
