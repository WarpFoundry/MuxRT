"""Replay every disagreeing answer in isolation and with reordered peers."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from check_client_burst import read, verify, measure_stream
from check_staggered import score
from client_burst import service, streamed
from staggered_panel import identity, quality_rows, four_panel, schedule_digest
from vllm_runtime import bf16_kv_bytes


def select(root, model, seed):
    panel = four_panel(model, seed)
    columns = quality_rows(model, quality_seed=seed)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(panel))
    kv = bf16_kv_bytes(json.loads((model/"config.json").read_text()), 4)
    answers = []
    configs = {}
    for prefix in ("bf16", "bf16-reverse"):
        for engine in ("muxrt", "vllm"):
            data = read(root, prefix+"-"+engine)
            trials = data.pop("trials")
            verify(data, expected, engine, "bf16", kv)
            if configs.setdefault(engine, data) != data:
                raise ValueError("configuration changed")
            _, _, result, _ = measure_stream(panel, trials)
            _, decoded = score(tok, *columns, zip(result[::2], result[1::2], strict=True))
            answers.append([s for pair in zip(*decoded, strict=True) for s in pair])
    tasks = [t for pair in zip(*columns, strict=True) for t in pair]
    queries = []
    for i, values in enumerate(zip(*answers, strict=True)):
        if len(set(values)) == 1:
            continue
        case = panel[i//4]
        pos = i%4
        for name, group, index in (("solo", [case[pos]], 0), ("original", case, pos),
                                   ("reverse", case[::-1], 3-pos)):
            queries.append((tasks[i], name, group, index))
    if not queries:
        raise ValueError("no disagreements")
    return queries, configs


def capture(path, model, queries, config, binary):
    report = {}
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        if any(config[key] != value for key, value in report.items()):
            raise ValueError("service changed")
        outputs = []
        key = 0
        for _, _, group, _ in queries:
            rows = streamed(proc, model, group, key)
            key += len(group)
            outputs.append([r["tokens"] for r in rows])
    path.write_text(json.dumps(dict(config, outputs=outputs,
                                    replay=schedule_digest([q[2] for q in queries])))+"\n")


def check(path, model, queries, config):
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    data = json.loads(path.read_text())
    outputs = data.pop("outputs")
    if data != dict(config, replay=schedule_digest([q[2] for q in queries])):
        raise ValueError("replay mismatch")
    for (task, name, group, index), rows in zip(queries, outputs, strict=True):
        if any(len(row) != n for row, (_, n) in zip(rows, group, strict=True)):
            raise ValueError("incomplete response")
        text = tok.decode(rows[index], skip_special_tokens=False)
        answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
        print(config["engine"], task["id"], name, repr(answer), "expected", repr(task["answer"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--binary", type=Path, help="Capture both services before checking")
    args = parser.parse_args()
    queries, configs = select(args.root, args.model, args.seed)
    for engine, config in configs.items():
        path = args.root/("context-"+engine+".json")
        if args.binary:
            capture(path, args.model, queries, config, args.binary if engine == "muxrt" else None)
        check(path, args.model, queries, config)
