"""Replay identical Qwen prompts on two native checkpoints including W8."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from paired import Monitor, request
from qwen_bench import setup, QUESTIONS, FACTS, normalize
from dual import fixture


def run(binary, model, prompts):
    tok, encode, render, stops, _ = setup(binary, model)
    monitor = Monitor()
    with TemporaryDirectory() as d:
        deploy = Path(d)/"installed"
        subprocess.run([binary, "import", model, deploy], check=True, stdout=subprocess.DEVNULL)
        name = json.loads((deploy/"package/muxrt_model.json").read_text())["model"]
        with subprocess.Popen([binary, "run", deploy/"deploy.json"], text=True, start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            def generate(ids, limit=64, stop=None):
                data = dict(input_ids=ids, max_new_tokens=limit, stop_ids=stop or [])
                return request(worker, Path(name), "generate", data)["token_ids"]

            warm = generate(prompts[0][1])
            rows = []
            for key, ids, baseline in prompts:
                start = perf_counter()
                tokens = generate(ids)
                elapsed = perf_counter()-start
                if len(tokens) != 64 or (not rows and tokens != warm):
                    raise ValueError("short or unstable generation")
                rows.append(dict(id=key, seconds=elapsed, tokens=tokens, bf16_match=tokens == baseline,
                                 resident_mib=monitor.sample(worker.pid)/2**20))
            quality = []
            for question, expected in QUESTIONS + FACTS:
                ids = generate(encode(render(question)), 16, stops)
                answer = tok.decode(ids, skip_special_tokens=True)
                quality.append(dict(question=question, answer=answer, expected=expected,
                                    match=normalize(answer) == expected))
            worker.stdin.close()
            if worker.wait(timeout=30):
                raise RuntimeError("worker failed")
    return dict(model=model.name, rows=rows, quality=quality,
                tokens_s=64*len(rows)/sum(r["seconds"] for r in rows),
                resident_mib=max(r["resident_mib"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = run(args.binary, args.model, fixture("native"))
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(report["model"], report["tokens_s"], report["resident_mib"],
          sum(row["match"] for row in report["quality"]), flush=True)
