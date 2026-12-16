"""Check transfer-aware residency with real variable-size device state."""
from pathlib import Path
from statistics import median
import tempfile

from tests.plugins.native_step_batch_so import batch, build_package, start
from tests.plugins.native_step_program import cuda_domain, session


def trial(root):
    worker, model = build_package(root, "snapshot.cu", 48)
    prepare = dict(op="prepare_fixed_pool", domain=cuda_domain(), peak_mib=1024, outside_pool_mib=128)
    options = dict(entry=str(worker), program="program", model=str(model))
    plan = dict(options=options, max_sessions=4, session_mib={"cpu:0": 15}, step_batch={"generate": 3})
    load = dict(op="load", plan=plan)
    unload = dict(op="unload")
    assert "without budgeted" in session(worker, [prepare, load, unload])[1]["error"]
    plan["session_mib"]["cpu:0"] = 16
    def tick(name):
        return dict(op="tick", id=name)

    messages = [prepare, load]
    # The newest row is cheapest. The two larger rows must stay resident.
    for width in (1, 4, 16):
        for _ in range(5):
            messages.extend([
                start("a", [3]*16, 2), start("b", [4]*16, 2), start("c", [5]*width, 2),
                tick("a"), tick("b"), tick("c"), start("urgent", [6]), tick("urgent"),
                batch("b", "c", "a"),
            ])
    # A restored row grows on decode. Its next save must query the new length.
    growth = len(messages)
    messages.extend([start("a", [1]*16, 2), start("b", [2]*16, 2), start("c", [3], 3),
                     batch("a", "b", "c"), start("d", [4]*4, 2), tick("d"), tick("c"),
                     tick("d"), batch("c", "a", "b")])
    # Malformed live sizes cannot bypass the host cap or retire a victim.
    messages.extend([start("x", [91], 2), start("y", [92], 2), start("z", [92], 2),
                     batch("x", "y", "z"), start("blocked", [6]), tick("blocked"),
                     batch("z", "x", "y"), unload])
    replies = session(worker, messages)
    both = replies[growth+6]["ok"]["telemetry"]
    assert both["slot_saved_bytes"] == 4 << 20 and both["slot_restored_bytes"] == 1 << 20
    again = replies[growth+7]["ok"]["telemetry"]
    assert again["slot_saved_bytes"] == 2 << 20 and again["slot_restored_bytes"] == 4 << 20
    resumed = replies[growth+8]["ok"]
    assert resumed[0]["ok"]["telemetry"]["slot_restored_bytes"] == 2 << 20
    assert [r["ok"]["output"]["tokens"] for r in resumed] == [[3]*3, [1]*2, [2]*2]
    assert "no valid step snapshot" in replies[-3]["error"]
    assert [r["ok"]["output"]["tokens"] for r in replies[-2]["ok"]] == [[92, 92], [91, 91], [92, 92]]
    i = 2
    for width in (1, 4, 16):
        saves, restores = [], []
        for _ in range(5):
            urgent = replies[i+7]["ok"]
            assert urgent["output"]["tokens"] == [6]
            save = urgent["telemetry"]
            assert save["slot_saved_bytes"] == width << 20
            rows = replies[i+8]["ok"]
            assert [r["ok"]["output"]["tokens"] for r in rows] == [[4, 4], [5, 5], [3, 3]]
            restored = [r["id"] for r in rows if "slot_restored_bytes" in r["ok"].get("telemetry", {})]
            assert restored == (["c"] if width < 16 else ["a"])
            transfer = next(r["ok"]["telemetry"] for r in rows if r["id"] in restored)
            assert transfer["slot_restored_bytes"] == width << 20
            saves.append(save["slot_save_ms"])
            restores.append(transfer["slot_restore_ms"])
            i += 9
        print(f"{width} MiB median save {median(saves):.3f} ms, restore {median(restores):.3f} ms")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        trial(Path(folder))
