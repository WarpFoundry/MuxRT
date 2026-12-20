"""Compare both denoiser imports, reject bad inputs and execute a descriptor edit."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import onnx

from denoise_plan import requests, run

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from builders.graph.denoiser import build


def reject(source, checkpoint, template, reason):
    try:
        build(source, checkpoint, template)
    except ValueError as error:
        if reason in str(error):
            return
        raise
    raise AssertionError(f"accepted {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "checkpoint", "exports", "package"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    source = args.exports/"denoiser.onnx"
    checkpoint = args.checkpoint.resolve()
    template = args.package/"plugin.json"
    descriptor = build(source, checkpoint, template)
    assert "torch" not in sys.modules
    assert descriptor == build(args.exports/"denoiser.pt2", checkpoint, template)
    assert descriptor == (args.package/"plugin.json").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        model = onnx.load(source)
        invalid = work/"bad.onnx"
        conv = next(n for n in model.graph.node if n.op_type == "Conv")
        group = next(a for a in conv.attribute if a.name == "group")
        group.i = 2
        onnx.save(model, invalid)
        reject(invalid, checkpoint, template, "bad Conv attributes")
        group.i = 1
        attn = next(n for n in model.graph.node if n.op_type == "Attention")
        heads = next((a for a in attn.attribute if a.name == "q_num_heads"), None)
        if heads is None:
            attn.attribute.append(onnx.helper.make_attribute("q_num_heads", 2))
        else:
            heads.i = 2
        onnx.save(model, invalid)
        reject(invalid, checkpoint, template, "unsupported ONNX node")
        if heads is None:
            del attn.attribute[-1]
        else:
            heads.i = 1
        attn.attribute.append(onnx.helper.make_attribute("is_causal", 1))
        onnx.save(model, invalid)
        reject(invalid, checkpoint, template, "unsupported ONNX node")
        del attn.attribute[-1]
        # Shape equality alone is insufficient to substitute a different tensor.
        shape = next(n for n in model.graph.node if n.op_type == "Shape")
        original = shape.input[0]
        shape.input[0] = "sample"
        onnx.save(model, invalid)
        reject(invalid, checkpoint, template, "unsupported spatial attention restore")
        shape.input[0] = original
        param = model.graph.initializer[0]
        param.raw_data = bytes([param.raw_data[0] ^ 1])+param.raw_data[1:]
        onnx.save(model, invalid)
        reject(invalid, checkpoint, template, "checkpoint mismatch")

        package = work/"edited"
        package.mkdir()
        shutil.copy2(args.package/"worker", package)
        path = package/"plugin.json"
        info = json.loads(descriptor)
        for edit, reason in [
            (lambda d: d["nodes"][0].update(implementation="unknown"), "unsupported denoiser implementation"),
            (lambda d: d["nodes"][3].update(implementation="implicit_3x3"), "unsupported implicit convolution"),
            (lambda d: d.update(version=2), "unsupported denoiser graph"),
            (lambda d: d["nodes"][0].update(inputs=[2]), "invalid denoiser edge"),
            (lambda d: d["nodes"][0].update(inputs=[1]), "bad projection"),
            (lambda d: d["nodes"][-1].update(op="unknown"), "unknown op"),
        ]:
            candidate = copy.deepcopy(info)
            edit(candidate["denoiser"])
            path.write_text(json.dumps(candidate))
            p = subprocess.run([package/"worker", "--inspect", checkpoint, path],
                               text=True, capture_output=True, timeout=30)
            assert p.returncode and reason in p.stderr, p.stderr

        # Flip a supported epilogue with unchanged shape and binary.
        nodes = info["denoiser"]["nodes"]
        assert nodes[-2]["op"] == "norm" and nodes[-2]["activate"]
        nodes[-2]["activate"] = False
        path.write_text(json.dumps(info))
        jobs = requests()[2:3]
        results = [run(args.host, checkpoint, pkg, work/str(i), jobs, False, None)[0]
                   for i, pkg in enumerate((args.package, package))]
        assert results[0] != results[1]
        print(json.dumps(dict(logical_nodes=len(nodes),
                              descriptor_sha256=hashlib.sha256(descriptor.encode()).hexdigest(),
                              rgb_sha256=[hashlib.sha256(data).hexdigest() for data in results]), indent=2))


if __name__ == "__main__":
    main()
