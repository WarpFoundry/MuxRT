"""Check production decode graph launches against the same plan without replay."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from builders.graph.wire import channel, receive


def run(host, deployment, chunks):
    def call(msg):
        proc.stdin.write((json.dumps(msg)+"\n").encode())
        proc.stdin.flush()
        return receive(proc)[0]

    outputs = []
    with channel([host, "stream", deployment, "--reuse"]) as proc:
        for i, length in enumerate((1, 127, 512, 15, 33, 257, 1)):
            prompt = [(j*13+i) % 257 for j in range(length)]
            job = dict(id=str(i), model="graph", task="forward",
                       input=dict(token_ids=prompt, more_generation=len(chunks)>1, max_new_tokens=chunks[0]))
            reply = call(job)
            prefix = []
            for seq, count in enumerate(chunks[1:]):
                partial = reply["partial"]
                ids = partial["token_ids"]
                if (ids[:len(prefix)] != prefix or len(ids) != sum(chunks[:seq+1])
                        or partial["position"] != length+len(ids)-1):
                    raise ValueError("wrong partial continuation")
                prefix = ids
                reply = call(dict(sequence=seq, end=seq==len(chunks)-2, data=dict(max_new_tokens=count)))
            ids = reply["ok"]["token_ids"]
            if ids[:len(prefix)] != prefix or len(ids) != sum(chunks):
                raise ValueError("wrong final continuation")
            outputs.append(ids)
    return outputs


def check(host, exports, plan):
    results = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for fmt in ("onnx", "pt2"):
            for enabled in (False, True):
                policy = dict(plan)
                if enabled:
                    policy["decode_graph"] = True
                path = root/"plan.json"
                path.write_text(json.dumps(policy))
                folder = root/f"{fmt}-{enabled}"
                subprocess.run([host, "import", "--graph", exports/("decoder."+fmt), folder,
                                "--plan", path, "--batch-size", "1"], check=True, stdout=subprocess.DEVNULL)
                deployment = folder/"deploy.json"
                config = json.loads(deployment.read_bytes())
                config["direct_stream"] = dict(turns=16, cpu_placement="inherit")
                deployment.write_text(json.dumps(config))
                for chunks in ([65], [2, 16, 1, 46]):
                    result = run(host, deployment, chunks)
                    if results and result != results[0]:
                        raise ValueError(f"mismatched IDs for {fmt} replay={enabled} chunks={chunks}")
                    results.append(result)
    return dict(requests=sum(map(len, results)), generated=65,
                ids_sha256=hashlib.sha256(json.dumps(results[0]).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "exports", "plan"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.host, args.exports, json.loads(args.plan.read_bytes()))))
