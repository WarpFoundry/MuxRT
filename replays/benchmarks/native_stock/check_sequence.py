"""Score complete answers up to the first configured stop token."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from check_layer_trace import read
from check_joint import check as check_client
from sequence_panel import prepare
from tokenizers import Tokenizer


def check(root, model, profile):
    check_client(root)
    panel = prepare(model, profile)
    digest = sha256((json.dumps(panel)+"\n").encode()).hexdigest()
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(s) for s in json.loads(profile.read_text())["stops"]}
    if None in stops:
        raise ValueError("unknown stop token")

    def answer(tokens):
        if len(tokens)!=64 or any(type(t)!=int for t in tokens):
            raise ValueError("invalid token array")
        end = next((i for i,t in enumerate(tokens) if t in stops), len(tokens))
        return tokenizer.decode(tokens[:end], skip_special_tokens=False).strip()

    responses = {}
    for arm in ("joint","observe"):
        ref = read(root,arm+"-panel")
        run = read(root,arm+"-sequence")
        if (any(run.get(k)!=ref.get(k) for k in ("engine","files","version","worker"))
                or run["panel"]!=digest):
            raise ValueError("different model, configuration or questions")
        responses[arm] = run["quality"]
    result = {}
    for row, joint, observe in zip(panel["rows"],responses["joint"],responses["observe"],strict=True):
        if joint["id"]!=row["id"] or observe["id"]!=row["id"]:
            raise ValueError("different question IDs")
        key = row["id"].split("/")[0]
        a,b = answer(joint["tokens"]), answer(observe["tokens"])
        item = result.setdefault(key, dict(joint=0,observe=0,changed=0,count=0))
        item["count"] += 1
        item["changed"] += a!=b
        for name, text in (("joint",a), ("observe",b)):
            item[name] += text.replace(", ",",")==row["answer"]
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","model","profile"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root,args.model,args.profile),indent=2))
