"""Check automatic four-session KV selection on a generic dense checkpoint."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(plugin, model):
    descriptor = json.loads((plugin / "plugin.json").read_text())
    assert descriptor["bf16_reduction"] == "auto" and "kv_dtype" not in descriptor
    config = json.loads((model / "config.json").read_text())
    dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    kv_bytes = 2 * 2 * 4 * 1024 * dim * config["num_key_value_heads"] * config["num_hidden_layers"]

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "plugin.json"

        def inspect(sessions, *, error=None, **options):
            settings = dict(descriptor, max_sessions=sessions, **options)
            if settings["bf16_reduction"] is None:
                del settings["bf16_reduction"]
            path.write_text(json.dumps(settings))
            run = subprocess.run([plugin / "worker", "--inspect", model, path],
                                 capture_output=True, text=True)
            if error:
                assert run.returncode and error in run.stderr, run
                return
            run.check_returncode()
            return json.loads(run.stdout)["target"]

        legacy = inspect(2)
        assert legacy == inspect(2, kv_dtype="FP32")
        assert "paged_kv_dtype" not in legacy.get("worker_options", {})
        wide = inspect(4)
        assert wide == inspect(4, kv_dtype="BF16")
        assert wide["max_sessions"] == wide["step_batch"]["generate"] == 4
        assert wide["open_batch_expand"]["generate"]["min_items"] == 17
        options = wide["worker_options"]
        assert options["paged_kv_bytes"] == kv_bytes
        assert options["paged_kv_dtype"] == "BF16"
        assert options["paged_accumulation"] == options["paged_logits_dtype"] == "FP32"
        assert "bf16_reduction" not in options
        assert "paged_activation_dtype" not in options
        assert inspect(4, paged_activation_dtype="FP32") == wide
        activated = inspect(4, paged_activation_dtype="BF16")["worker_options"]
        assert activated == dict(options, paged_activation_dtype="BF16")
        inspect(2, paged_activation_dtype="BF16", error="invalid activation dtype")
        inspect(4, paged_activation_dtype="FP16", error="invalid activation dtype")
        assert inspect(2, kv_dtype="BF16")["worker_options"]["paged_kv_bytes"] == kv_bytes // 2
        for override in (dict(kv_dtype="FP32"), dict(bf16_reduction=None)):
            inspect(4, error="four sessions require the BF16 KV plan", **override)
        inspect(4, kv_dtype="FP16", error="invalid KV dtype")
        inspect(3, error="max_sessions must be 2 or 4")
        print(model.name, "automatic paged BF16 KV bytes", kv_bytes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("model", type=Path)
    verify(**vars(parser.parse_args()))
