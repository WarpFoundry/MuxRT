"""Generate deterministic Chinese lookup tasks using the native CLI template."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

PROFILE = Path(__file__).resolve().parents[3]/"extensions/dense-cuda/qk-norm/plugin.json"


def inventory(i):
    return f"{(i*73+14)%997:03}"


def prompt(i):
    body = "".join(f"仓库{j:02}有{inventory(j)}箱。\n" for j in range(85))
    return f"以下是仓库库存记录。\n{body}仓库{i:02}有多少箱？只输出数字。 /no_think"


def prepare(model):
    profile = json.loads(PROFILE.read_text())
    path = model/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    rows = []
    for i in (39, 0, 5, 10, 15, 20, 25, 30, 35, 45, 50, 55, 60, 65, 75, 84):
        text = profile["prefix"] + prompt(i) + profile["suffix"]
        rows.append(dict(id=str(i), tokens=tokenizer.encode(text, add_special_tokens=False).ids,
                         answer=inventory(i)))
    return dict(tokenizer=sha256(path.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(prepare(args.model))+"\n")
