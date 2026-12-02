"""A reference autoregressive target whose state depends on the entire prefix."""


class Model:
    def next_token(self, history):
        return sum(history) % 7 + 1

    def verify(self, state, proposals):
        predictions = []
        for proposal in proposals:
            predictions.append(self.next_token(state))
            state.append(proposal)
        return [*predictions, self.next_token(state)]

    def __call__(self, task, request):
        state = list(request["prompt"])
        if task == "score":
            return self.next_token(state)
        for _ in range(request["limit"]):
            state.append(self.next_token(state))
        return state[len(request["prompt"]):]


def load(context):
    return Model()
