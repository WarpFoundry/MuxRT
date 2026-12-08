"""Keep only the retired worker's reply descriptor across an actual CUDA worker exit."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep


def wait(path):
    limit = monotonic() + 45
    while not path.is_file():
        if monotonic() >= limit:
            raise TimeoutError(path)
        sleep(0.01)


def load(plan):
    import torch
    from plugins.common.tasks.one_shot import SingleForward

    root = Path(os.environ["MUXRT_TEST_CONTROL"])

    def compute(value):
        return int((scale * value).item())

    def bind(selected):
        nonlocal scale
        expected = {"forward": {"weights": "cuda-int32"}}
        assert selected == expected
        scale = torch.tensor(2, dtype=torch.int32, device="cuda")
        return expected

    def predict(task, value):
        answer = compute(value)
        if task == "pending":
            if not (root / "lost").exists():
                (root / "lost").write_text(str(os.getpid()))
                subprocess.Popen([sys.executable, __file__, "--late", str(answer)], stdin=subprocess.DEVNULL)
                os._exit(73)
            (root / "replacement-running").touch()
            wait(root / "finish")
        return answer

    scale = None
    runner = SingleForward(predict)
    runner.bind_stages = bind
    runner.fixed_warmup = lambda plan: {"sample": compute(1)}
    return runner


if __name__ == "__main__":
    if sys.argv[1:2] == ["--late"]:
        root = Path(os.environ["MUXRT_TEST_CONTROL"])
        wait(root / "replacement-running")
        wire = json.dumps({"ok": {"phase": "forward", "output": int(sys.argv[2])}}) + "\n"
        try:
            os.write(1, wire.encode())
            state = "written"
        except BrokenPipeError:
            state = "closed"
        marker = root / "reply.tmp"
        marker.write_text(state)
        marker.rename(root / "reply-attempt")
    else:
        from runtime.task_worker import serve
        serve(load)
