"""Replay a real Qwen checkpoint at byte-exact export and restore limits."""

import argparse
import importlib.util
import json
from pathlib import Path
from tests.harness.model_sources import load_qwen_sources
import tempfile
from unittest.mock import patch

from tests.harness.service import ROOT

load_qwen_sources()
import checkpoint
from runner import Instance


def replay(plan, codec, baseline):
    worker = Instance(plan)
    request = dict(
        id="live",
        task="next-token",
        input=dict(
            input_ids=[42 + i * 13 % 709 for i in range(53)], select_ids=[23, 42]
        ),
    )

    def finish():
        while True:
            result = worker.tick("live")
            if result["output"] is not None:
                worker.release_session("live")
                return result["output"]

    worker.open(request)
    assert worker.tick("live")["output"] is None
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        full = root / "full"
        full.mkdir()
        saved = codec.export(worker, "live", full)
        total = sum(p.stat().st_size for p in full.iterdir())
        assert saved["bytes"] == total
        payload = saved["placement"]["destination_bytes"]["cpu"]
        trials = {}
        for name, limit in (
            ("tensors_only", payload),
            ("short_one", total - 1),
            ("exact", total),
        ):
            folder = root / name
            folder.mkdir()
            transfers = worker.graph.transfers
            with patch.object(
                transfers, "place_group", wraps=transfers.place_group
            ) as copy:
                try:
                    event = codec.export(worker, "live", folder, limit)
                    accepted = True
                    assert event["bytes"] == total
                except ValueError as error:
                    accepted = False
                    assert "allowance" in str(error), error
            assert copy.called == accepted == (baseline or limit == total)
            assert accepted or not list(folder.iterdir())
            trials[name] = {
                "limit": limit,
                "exported": accepted,
                "staged_tensors": copy.called,
            }
        expected = finish()
        for name, result in trials.items():
            limit = result["limit"]
            with patch.object(codec, "load_file", wraps=codec.load_file) as load:
                try:
                    codec.restore(worker, "live", full, limit)
                    restored = True
                except ValueError as error:
                    assert "allowance" in str(error), error
                    restored = False
            assert restored == (baseline or limit == total)
            assert load.called == restored and ("live" in worker.sessions) == restored
            if restored:
                assert finish() == expected
            result.update(restored=restored, opened_tensor_file=load.called)
        # The previous implementation used safetensors.torch.save_file. Restore
        # its on-disk format with the complete file size as the budget.
        from safetensors.torch import save_file

        original = codec.load_file(full / "state.safetensors")
        save_file(original, full / "state.safetensors.copy")
        (full / "state.safetensors.copy").replace(full / "state.safetensors")
        native_size = sum(p.stat().st_size for p in full.iterdir())
        codec.restore(worker, "live", full, native_size)
        assert finish() == expected
        return dict(
            variant=plan["id"],
            checkpoint_bytes=total,
            tensor_bytes=payload,
            metadata_bytes=total - payload,
            trials=trials,
            native_writer_restored=True,
            reference=expected,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    plan = next(
        p
        for p in json.loads(args.catalog.read_text())["plans"]
        if "next-token" in p["tasks"]
    )
    plan = dict(plan, chunk=12)
    codec = checkpoint
    if args.baseline:
        spec = importlib.util.spec_from_file_location("old_checkpoint", args.baseline)
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
    args.result.write_text(
        json.dumps(replay(plan, codec, bool(args.baseline)), indent=2) + "\n"
    )
