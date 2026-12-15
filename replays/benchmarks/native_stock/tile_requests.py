"""Compare first-token latency in fresh native services in ABBA order."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from dual import fixture


def run(binary, model):
    with TemporaryDirectory() as tmp:
        deploy = Path(tmp)/"installed"
        subprocess.run([binary, "import", model, deploy], check=True, stdout=subprocess.DEVNULL)
        with (deploy/"package/worker").open("rb") as stream:
            worker = file_digest(stream, "sha256").hexdigest()
        trials = []
        with subprocess.Popen([binary, "run", deploy/"deploy.json"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            prompts = fixture("native")
            for trial in range(6):
                rows = []
                for i, (key, ids, _) in enumerate(prompts):
                    job = dict(id=str(trial*len(prompts)+i), model=model.name, task="generate",
                               trace=True, input=dict(input_ids=ids, max_new_tokens=1))
                    line = json.dumps(job)
                    start = perf_counter_ns()
                    print(line, file=proc.stdin, flush=True)
                    raw = proc.stdout.readline()
                    wall = (perf_counter_ns()-start)/1000
                    reply = json.loads(raw)
                    step, = reply["trace"]
                    token, = reply["ok"]["token_ids"]
                    if reply["id"] != job["id"] or step["phase"] != "prefill":
                        raise ValueError("unexpected prefill result")
                    rows.append(dict(id=key, token=token, wall_us=wall, inputs=len(ids),
                                     first_us=step["finish_us"]-reply["request_accepted_us"]))
                trials.append(rows)
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("worker failed")
        return dict(worker=worker, trials=trials)


if __name__ == "__main__":
    control, candidate, checkpoint = map(Path, sys.argv[1:])
    print(json.dumps([run(binary, checkpoint) for binary in (control, candidate, candidate, control)]))
