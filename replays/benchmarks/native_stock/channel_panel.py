"""Prepare a deterministic, subject-balanced MMLU-Pro single-token panel."""
from hashlib import sha256
import json
from pathlib import Path

SUBJECTS = ("business", "economics", "history", "math", "philosophy", "psychology")


def prepare(data, model, profile, prefill=True, exclude=(), *, subjects=SUBJECTS):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    template = json.loads(profile.read_text())
    table = pq.read_table(data).to_pylist()
    letters = "ABCDEFGHIJ"
    ids = [tokenizer.encode(letter, add_special_tokens=False).ids for letter in letters]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError("expected one token per choice")
    rows = []
    for subject in subjects:
        subset = [r for r in table if r["category"] == subject and r["question_id"] not in exclude]
        subset.sort(key=lambda r: sha256(f'muxrt-w8-v1/{r["question_id"]}'.encode()).digest())
        count = 0
        for item in subset:
            options = item["options"]
            if not 2 <= len(options) <= 10 or letters[item["answer_index"]] != item["answer"]:
                raise ValueError("invalid options")
            text = item["question"]+"\n"+"\n".join(f"{l}. {v}" for l, v in zip(letters, options))
            prompt = template["prefix"]+text+"\nReply with the letter only."+template["suffix"]
            if prefill:
                prompt += "The correct answer is ("
            tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
            if len(tokens) > 1023:
                continue
            rows.append(dict(id=item["question_id"], subject=subject, answer=item["answer"],
                             choices=len(options), tokens=tokens))
            count += 1
            if count == 64:
                break
        if count != 64:
            raise ValueError("incomplete subject")
    return dict(data=sha256(data.read_bytes()).hexdigest(), tokenizer=sha256((model/"tokenizer.json").read_bytes()).hexdigest(),
                letters=dict(zip(letters, (t[0] for t in ids))), rows=rows)


def labels(plain, prefix):
    a, b = (json.loads(path.read_bytes()) for path in (plain, prefix))

    def strip(panel):
        return dict(data=panel["data"], tokenizer=panel["tokenizer"], letters=panel["letters"],
                    rows=[{k:v for k,v in row.items() if k!="tokens"} for row in panel["rows"]])

    if strip(a) != strip(b):
        raise ValueError("different question ids, options or tokenizer")
    return dict(**strip(a), plain=sha256(plain.read_bytes()).hexdigest(),
                prefix=sha256(prefix.read_bytes()).hexdigest())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "model", "profile"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--exclude", type=Path, help="JSON panel whose question IDs are excluded")
    args = parser.parse_args()
    exclude = set()
    if args.exclude:
        import gzip
        read = gzip.open if args.exclude.suffix == ".gz" else open
        with read(args.exclude, "rt") as f:
            previous = json.load(f)
        if previous["data"] != sha256(args.data.read_bytes()).hexdigest():
            parser.error("excluded panel refers to another dataset")
        exclude = {row["id"] for row in previous["rows"]}
    print(json.dumps(prepare(args.data, args.model, args.profile, not args.plain, exclude)))
