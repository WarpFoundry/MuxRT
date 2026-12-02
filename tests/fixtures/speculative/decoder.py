"""A deliberately inaccurate draft exercises target cache rollback over several rounds."""

from runtime.speculation import greedy_commit


def bind(target, context, options):
    def round_(state, limit):
        prefix = len(state)
        # The first guess matches; the second is outside the target vocabulary.
        guesses = [target.next_token(state), options["mismatch"]]
        verified = target.verify(state, guesses)
        emitted, accepted = greedy_commit(guesses, verified, limit)
        del state[prefix + accepted:]
        state.extend(emitted[accepted:])
        return accepted

    def predict(task, request):
        if task != "generate":
            return target(task, request)
        state = list(request["prompt"])
        end = len(state) + request["limit"]
        while len(state) < end:
            round_(state, end - len(state))
        return state[len(request["prompt"]):]

    def probe(config):
        state = list(config["prompt"])
        accepted = round_(state, 2)
        expected = target("generate", {"prompt": config["prompt"], "limit": 2})
        return {"ready": accepted == config.get("expect_accepted", 1) and state == config["prompt"] + expected,
                "accepted": accepted, "proposed": 2}

    predict.plugin_warmups = {"speculative_decoding": probe}
    return predict
