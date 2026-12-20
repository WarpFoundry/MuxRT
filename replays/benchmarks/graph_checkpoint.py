"""Compare installed BF16 weights, Torch export, ONNX, and native grouped attention."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from builders.graph.batch import digest as graph_digest, sha
from .graph_baseline import checkpoint_digest

PROMPTS = ("The capital of France is", "One plus one is",
           "The largest planet in the solar system is", "In the beginning",
           "Water freezes at", "A triangle has", "Once upon a time,",
           "The quick brown fox jumps over")


@torch.no_grad()
def reference(source, count, prompts):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="eager").eval().cuda()
    cases, full, cached = [], [], []
    for text in prompts:
        prompt = tokenizer.encode(text)
        if not prompt:
            raise ValueError("each prompt must encode at least one token")
        ids, scores = prompt.copy(), []
        for _ in range(count):
            row = model(torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1].float().cpu()
            scores.append(row)
            ids.append(int(row.argmax()))
        cases.append((prompt, ids[len(prompt):], torch.stack(scores)))
        # The same causal prefix is also valid inside one longer forward.
        # Keep both controls teacher-forced to isolate numerical shape effects.
        tokens = torch.tensor([ids[:-1]], device="cuda")
        full.append(model(tokens, use_cache=False).logits[0, len(prompt)-1:].float().cpu())
        past, rows = None, []
        for step in range(count):
            end = len(prompt) + step
            chunk = tokens[:, end-1:end] if step else tokens[:, :end]
            output = model(chunk, cache=past, use_cache=True)
            past = output.cache
            assert past is not None and past.get_seq_length() == end
            rows.append(output.logits[0, -1].float().cpu())
        cached.append(torch.stack(rows))
    return cases, torch.stack(full), torch.stack(cached)


def compare(scores, expected):
    assert scores.shape == expected.shape and torch.isfinite(scores).all() and torch.isfinite(expected).all()
    kl = torch.nn.functional.kl_div(scores.log_softmax(-1), expected.softmax(-1), reduction="none").sum(-1)
    return dict(top1_mismatches=(scores.argmax(-1) != expected.argmax(-1)).nonzero().tolist(),
                max_logit_error=float((scores-expected).abs().max()), mean_kl=float(kl.mean()),
                max_kl=float(kl.max()))


def run(host, folder, cases, trace, limit=None):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_MEASURE_WORKER_STEPS=str(int(trace)))
    env.pop("PYTHONPATH", None)
    deploy = folder/"deploy.json"
    plan, = json.loads(subprocess.check_output([host, "resolve", deploy], env=env))["plans"]
    command = ([host.parent/"examples"/"stream_input", deploy, plan["id"], "--reuse"]
               if trace else [host, "run", deploy])
    jobs = []
    for i, (prompt, gold, _) in enumerate(cases):
        # Teacher forcing fixes the input even when greedy trajectories diverge.
        data = dict(token_ids=prompt+gold[:-1] if trace else prompt,
                    max_new_tokens=1 if trace else len(gold), trace_logits=trace)
        if limit:
            data["prefill_rows"] = limit
        jobs.append(dict(id=str(i), model="graph", task="forward", trace=trace, input=data))
    lines = "".join(json.dumps(job)+"\n" for job in jobs)
    out = subprocess.check_output(command, input=lines, text=True, env=env, timeout=180)
    rows = list(map(json.loads, out.splitlines()))
    assert len(rows) == len(jobs)
    if not trace:
        rows.sort(key=lambda r: int(r["id"]))
    result = []
    for row, (prompt, gold, _) in zip(rows, cases, strict=True):
        assert "ok" in row, str(row)[:300]
        if trace:
            samples = [op for t in row["trace"] for op in t["resources"]["operators"] if "logits" in op]
            assert [s["position"] for s in samples] == list(range(len(prompt)+len(gold)-1))
            result.append(torch.tensor([s["logits"] for s in samples[len(prompt)-1:]]))
        else:
            result.append(row["ok"]["token_ids"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "optimizer", "source", "exports"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prompts", type=Path, help="UTF-8 JSON array of prompt strings")
    parser.add_argument("--include-default-prompts", action="store_true",
                        help="prepend the built-in prompts to the supplied panel")
    parser.add_argument("--reference-accumulation", choices=("default", "fp32-serial"),
                        default="default", help="explicit Torch diagnostic, leaves native kernels unchanged")
    parser.add_argument("--require-exact-logits", action="store_true",
                        help="fail on any reference logit or greedy trajectory difference")
    parser.add_argument("--require-reference-match", action="store_true",
                        help="exit with failure after writing results if any greedy ID differs")
    args = parser.parse_args()
    prompts = PROMPTS
    if args.prompts:
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        if not isinstance(prompts, list) or not prompts or not all(isinstance(t, str) and t.strip() for t in prompts):
            parser.error("--prompts must contain a nonempty array of nonblank strings")
    if args.include_default_prompts:
        if not args.prompts:
            parser.error("--include-default-prompts requires --prompts")
        prompts = [*PROMPTS, *prompts]
    torch.set_num_threads(4)
    matmul = torch.backends.cuda.matmul
    if args.reference_accumulation == "fp32-serial":
        # cuBLASLt exposes independent controls for intermediate rounding and
        # split-K. Keep both disabled to match the native serial MMA chain.
        torch.backends.cuda.preferred_blas_library("cublaslt")
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
    arithmetic = dict(mode=args.reference_accumulation,
                      preferred_blas=str(torch.backends.cuda.preferred_blas_library()),
                      reduced_precision=matmul.allow_bf16_reduced_precision_reduction,
                      split_k=getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None))
    if args.reference_accumulation == "fp32-serial" and (
            arithmetic["reduced_precision"] or arithmetic["split_k"] is not False):
        raise RuntimeError("Torch backend does not expose the requested FP32 accumulation controls")
    cases, full, cached = reference(args.source, 16, prompts)
    torch.cuda.empty_cache()
    native = trajectories = identity = None
    max_replay_error = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("pt2", "onnx"):
            path = args.exports/f"decoder.{name}"
            base = root/name
            # Exercise the production importer in isolation. Neither source
            # framework may depend on the other for decoding the graph.
            disabled = "torch" if name == "onnx" else "onnx"
            subprocess.run([sys.executable, "-c", """
import sys
sys.modules[sys.argv.pop(1)] = None
from builders.graph.cli import main
main()
""", disabled, path, base, "--worker", args.worker], check=True)
            mapping = json.loads((base/"mapping.json").read_text())
            package = base/"package"
            graph = json.loads((package/"muxrt_model.json").read_bytes())["targets"]["cuda"]["worker_options"]["graph"]
            observed = dict(graph_sha256=graph_digest(graph), weights_sha256=sha(package/"weights.bin"))
            if identity is None:
                identity = observed
                nodes, weights = len(graph["nodes"]), len(graph["constants"])
            if observed != identity or any(mapping[k] != v for k, v in observed.items()):
                raise ValueError("imported graph or weights differ across sources")
            for mode in ("incremental", "replay"):
                dest, plan = root/f"{name}-{mode}", root/f"{name}-{mode}.json"
                subprocess.run([sys.executable, "-I", args.optimizer, base, plan, "--greedy"] +
                               (["--replay"] if mode == "replay" else []), check=True)
                subprocess.run([sys.executable, "-m", "builders.graph", base, dest, "--plan", plan,
                                "--worker", args.worker], check=True)
                result = run(args.host, dest, cases, trace=False)
                scores = torch.stack(run(args.host, dest, cases, trace=True))
                if native is None:
                    native, trajectories = scores, result
                assert trajectories == result, (name, mode, result)
                max_replay_error = max(max_replay_error, float((scores-native).abs().max()))
                torch.testing.assert_close(scores, native, rtol=0, atol=0)
                if mode == "incremental":
                    assert run(args.host, dest, cases, trace=False, limit=1) == trajectories
                    states = len(json.loads(plan.read_text())["history"])
                # Release the staged weights and runtime cache before the next
                # combination. Only the reference tensors and digests are reused.
                shutil.rmtree(dest)
                print(name, mode, "checked", file=sys.stderr, flush=True)
            shutil.rmtree(base)

    expected = torch.stack([item[2] for item in cases])
    metrics = compare(native, expected)
    mismatches = metrics.pop("top1_mismatches")
    digest = checkpoint_digest(args.source)
    # Select the largest absolute vocabulary error per prompt even when
    # greedy IDs agree. Keep the earliest position for tied maxima.
    peaks = (native-expected).abs().amax(dim=-1)
    largest = [dict(prompt_index=i, step=step, max_logit_error=float(peaks[i, step]),
                    reference_id=int(expected[i, step].argmax()), native_id=int(native[i, step].argmax()))
               for i, step in enumerate(peaks.argmax(dim=-1).tolist()) if peaks[i, step] > 0]
    report = dict(largest_errors=largest, **identity, reference_arithmetic=arithmetic, checkpoint_sha256=digest, transformers=transformers.__version__, nodes=nodes, weights=weights, histories=states,
                  device=torch.cuda.get_device_name(), torch=torch.__version__,
                  worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest(),
                  native_replay_max_error=max_replay_error, reference_positions=expected.size(0)*expected.size(1),
                  reference_controls=dict(full_sequence=compare(full, expected), cached=compare(cached, expected)),
                  native_vs_cached=compare(native, cached),
                  exact_reference_match=not mismatches and all(c[1] == ids for c, ids in zip(cases, trajectories)),
                  top1_mismatches=[dict(prompt_index=i, step=j, reference_id=int(expected[i,j].argmax()),
                                        native_id=int(native[i,j].argmax()), reference_top2=expected[i,j].topk(2).values.tolist(),
                                        native_top2=native[i,j].topk(2).values.tolist()) for i,j in mismatches],
                  **metrics, cases=[dict(prompt=text, reference=case[1], native=ids)
                      for text, case, ids in zip(prompts, cases, trajectories, strict=True)])
    print(json.dumps(report, indent=2))
    if args.require_exact_logits and report["max_logit_error"] != 0:
        raise SystemExit("reference logit mismatch")
    if (args.require_reference_match or args.require_exact_logits) and not report["exact_reference_match"]:
        raise SystemExit("reference token mismatch")


if __name__ == "__main__":
    main()
