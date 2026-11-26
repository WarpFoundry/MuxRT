import json, sys, time, traceback
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(
    description="Run a cold single-request text or decision smoke test."
)
parser.add_argument("models", type=Path, nargs="+")
parser.add_argument("--bases", type=Path)
parser.add_argument("--keep-mib", type=int, default=9500)
args = parser.parse_args()
repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "plugins/qwen"))
from runner import Instance
import torch

for path in args.models:
    name = path.name
    try:
        path = path.resolve()
        is_kev = name.startswith("kev")
        weights = (
            path
            if not (path / "adapter_config.json").exists()
            else args.bases
            / json.loads((path / "adapter_config.json").read_text())[
                "base_model_name_or_path"
            ].split("/")[-1]
        )
        if not weights.is_dir():
            raise ValueError("base not present")
        task = "classify" if is_kev else "chat"
        options = dict(
            weights=str(weights),
            library=str(repo / "build/edge_native.so"),
            keep_mib=args.keep_mib,
            tokenizer=str(path),
        )
        if is_kev:
            options["head"] = str(path / "head.pt")
        if path != weights:
            options["adapter"] = str(path)
        plan = dict(
            compute=["cuda:0"], options=options, tasks=[task], context=1024, chunk=128
        )
        t = time.monotonic()
        worker = Instance(plan)
        setup = time.monotonic() - t
        data = (
            dict(
                state="The parcel was delivered to Marie.",
                question="Who received the parcel?",
                options=["Marie", "David"],
            )
            if is_kev
            else dict(
                messages=[
                    dict(
                        role="user",
                        content="What is 6 times 7? Reply with just the two digits.",
                    )
                ],
                chat_template_kwargs=dict(enable_thinking=False),
                temperature=0,
                max_tokens=4,
            )
        )
        worker.open(dict(id="a", task=task, input=data))
        t = time.monotonic()
        phases = []
        while True:
            row = worker.tick("a")
            phases.append(row["phase"])
            if row["output"] is not None:
                break
        result = dict(
            model=name,
            setup_s=setup,
            infer_s=time.monotonic() - t,
            phases=phases,
            output=row["output"],
            peak_cuda_mib=torch.cuda.max_memory_allocated() / 1048576,
        )
        print(json.dumps(result), flush=True)
        del worker
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    except Exception as exc:
        raise RuntimeError(f"{name}: smoke failed") from exc
