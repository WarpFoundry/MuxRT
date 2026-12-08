"""Check observable boundaries when several Whisper decoder steps share a report."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from replays.benchmarks.stage_composition.whisper_decoder_turns import decoder_turns


def check(steps, expected, *, hint=False, budget=42, clocks=(0,)):
    backend = SimpleNamespace(managed=None, step=Mock(side_effect=next))
    session = iter(steps)
    clock = iter(clocks)
    with patch("time.perf_counter", side_effect=lambda: next(clock, clocks[-1])), patch(
        "runtime.cooperation.yield_requested", return_value=hint
    ):
        actual = decoder_turns(backend, 4, report_once=True)(session, budget)
    assert actual == expected, actual
    backend.step.assert_called_once()
    return list(session)


def run():
    def tokens(count):
        return [dict(phase="asr_decode", next_phase="asr_decode", tokens=1) for _ in range(count)]

    result = dict(phase="asr_decode", next_phase="asr_decode", tokens=4)
    assert len(check(tokens(6), result)) == 2
    for conditions in (dict(hint=True), dict(budget=0), dict(budget=5, clocks=(0, 0.003))):
        assert len(check(tokens(3), tokens(1)[0], **conditions)) == 2
    for boundary in (dict(phase="asr_final", output={"text": "done"}),
                     dict(phase="asr_listen", next_phase="asr_encode", input_boundary={"update": 3})):
        assert len(check([*tokens(2), boundary, *tokens(1)], dict(boundary, tokens=2))) == 1
    encode = dict(phase="asr_encode", next_phase="asr_decode")
    assert len(check([encode, *tokens(1)], encode)) == 1


if __name__ == "__main__":
    run()
