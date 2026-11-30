"""Check indexed matches and complete hybrid restore boundaries against cold device execution."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def replay(catalog, root):
    (plan,) = catalog["plans"]
    seed = [42 + 13 * i % 709 for i in range(63)]
    cases = {
        "branch": seed[:53] + [480, 481, 482, 483, 484, 485],
        "at_checkpoint": seed[:40],
    }

    def submit(sock, name, tokens, scope="local-regression"):
        result = call(
            sock,
            {
                "id": name,
                "plan": plan["id"],
                "task": "next-token",
                "trace": True,
                "input": {
                    "input_ids": tokens,
                    "select_ids": [42, 43, 44, 45, 46],
                    "prefix_share_scope": scope,
                },
            },
        )
        assert "ok" in result, result
        steps = [t for t in result["trace"] if t["phase"] == "prefill"]
        return result["ok"], steps

    expected = {}
    for name, tokens in cases.items():
        with serve(root, catalog, os.environ.copy()) as sock:
            expected[name], cold = submit(sock, name, tokens)
            assert cold[0]["resources"]["prefix_lookup"]["matched_tokens"] == 0

    with serve(root, catalog, os.environ.copy()) as sock:
        _, original = submit(sock, "seed", seed)
        assert [t["tokens"] for t in original] == [12, 8, 12, 8, 12, 8, 3]
        assert original[-1]["resources"]["prefix_entries"] == 3
        cases_report = {}
        for name, tokens in cases.items():
            output, steps = submit(sock, name, tokens)
            lookup = steps[0]["resources"]["prefix_lookup"]
            matched, restored = (53, 40) if name == "branch" else (40, 20)
            assert (
                lookup["matched_tokens"] == matched
                and lookup["restored_tokens"] == restored
            )
            assert lookup["matched_tokens_to_replay"] == matched - restored
            assert (
                lookup["remaining_prefill_tokens"]
                == sum(t["tokens"] for t in steps)
                == len(tokens) - restored
            )
            assert lookup["resident_bytes"][plan["compute"][0]] > 0
            assert output == expected[name], (name, expected[name], output)
            cases_report[name] = {
                **lookup,
                "prefill_widths": [t["tokens"] for t in steps],
                "cold_output_matches": True,
                "output": output,
            }
        _, private = submit(sock, "private", cases["branch"], "other")
        assert all(
            "prefix_lookup" not in t["resources"]
            and "prefix_hit_tokens" not in t["resources"]
            for t in private
        )
        result = {
            "seed_prefill_widths": [t["tokens"] for t in original],
            "checkpoint_count": 3,
            "outside_scope_prefill_tokens": sum(t["tokens"] for t in private),
            "cases": cases_report,
        }
        if plan.get("memory_profile"):
            state = call(sock, {"instances": True})["instances"][plan["id"]]
            report = state["lifecycle"]["memory_profile"]
            assert report["load"]["resident_pool"]["quota"] > 0
            assert report["resident_with_pool_mib"] > report["resident_mib"]
            result["profile"] = report
            result["resident_grant_mib"] = state["resident_mib"][plan["compute"][0]]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_catalog", type=Path)
    parser.add_argument("int8_catalog", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for layout, path in [
            ("native", args.native_catalog),
            ("int8-token-head", args.int8_catalog),
        ]:
            config = json.loads(path.read_text())
            assert config["plans"][0]["options"]["kv_format"] == layout
            result[layout] = replay(config, Path(tmp))
    args.report.write_text(json.dumps(result, indent=2) + "\n")
