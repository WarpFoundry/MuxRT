"""Whisper decoder turn providers for a package-owned ABI worker."""


def decoder_turns(backend, limit, report_once=False):
    from time import perf_counter
    from runtime.cooperation import yield_requested

    step = backend.step

    def advance(session, budget_ms, single):
        started = perf_counter()
        deadline = started + budget_ms * 0.001
        result = single(session)
        tokens = result.get("tokens", 0)
        for _ in range(1, limit):
            if result.get("next_phase") != "asr_decode" or result["phase"] != "asr_decode":
                break
            now = perf_counter()
            if now + (now - started) >= deadline or yield_requested():
                break
            started = now
            result = single(session)
            tokens += result.get("tokens", 0)
        if tokens:
            result["tokens"] = tokens
        return result

    if report_once:
        if backend.managed is not None:
            raise ValueError("turn-level reporting requires resident decoder weights")

        def run(session, budget_ms):
            def turn():
                yield advance(session, budget_ms, next)
            # The package backend synchronizes its stream and samples memory once
            # after this iterator returns the complete turn to MuxRT.
            return step(turn())
        return run
    return lambda session, budget_ms: advance(session, budget_ms, step)


def report_turn(backend, limit):
    return decoder_turns(backend, limit, report_once=True)
