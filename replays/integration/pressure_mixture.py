"""Compare fixed one-session memory shares and dynamic admission under the same four-model trace."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

from replays.integration.live_mixture import replay
from replays.integration.mixture_headroom import GPU_LIMIT, HOST_LIMIT
from tests.harness.service import ROOT, call, chat, journal_path


def single_session_shares(catalog):
    shares = {}
    for plan in catalog["plans"]:
        work = plan.get("batch_work_mib", [plan["work_mib"]])[0]
        shares[plan["id"]] = {
            d: plan["resident_mib"].get(d, 0) + plan["session_mib"].get(d, 0)
            + max(work.get(d, 0), plan.get("load_work_mib", {}).get(d, 0))
            for d in catalog["devices"]
        }
    return shares


class Pressure:
    def __init__(self, folder, catalog, fixed, capacity_catalog=None, deadline_burst=1):
        self.deadline_burst = deadline_burst
        self.clock = folder / "start"
        self.logs = folder / "logs"
        self.env = {
            "MUXRT_LOG_DIR": str(self.logs),
            "MUXRT_LOG_LEVEL": "info",
            "MUXRT_LOG_FILE_BYTES": str(1 << 24),
            "MUXRT_LOG_QUEUE": "4096",
        }
        self.stopped = threading.Event()
        self.threads = ThreadPoolExecutor(3)
        self.shares = single_session_shares(catalog)
        self.fixed = fixed
        if fixed:
            for plan in catalog["plans"]:
                plan["max_sessions"] = 1
        budget_shares = single_session_shares(capacity_catalog) if capacity_catalog else self.shares
        assert budget_shares.keys() == self.shares.keys()
        self.limits = {}
        for d in catalog["devices"]:
            cap = sum(share[d] for share in budget_shares.values())
            assert cap <= catalog["devices"][d]
            self.limits[d] = catalog["devices"][d] = cap
        for row in catalog["memory_probes"].values():
            (domain,) = row["domains"]
            command = row["command"]
            row["command"] = {
                "program": sys.executable,
                "args": [
                    str(ROOT / "replays/integration/mixture_headroom.py"),
                    str(self.clock),
                    domain,
                    command["program"],
                    *command.get("args", []),
                ],
            }

    def start(self, sock, begin, duration, decision, expected, server_pid):
        self.server_pid = server_pid
        self.sock = sock
        self.wall_start = time.time_ns() // 1000 - round((time.monotonic() - begin) * 1_000_000)
        pending = self.clock.with_suffix(".new")
        pending.write_text(json.dumps([begin, duration]))
        pending.replace(self.clock)
        self.deadlines = self.threads.submit(
            self.timed_decisions, begin, duration, decision, expected
        )
        self.monitor = self.threads.submit(self.sample)
        self.cancels = self.threads.submit(self.cancel_requests, begin, duration)

    def timed_decisions(self, begin, duration, decision, expected):
        def issue(ident, at):
            start = time.monotonic()
            reply = call(self.sock, dict(decision, id=ident, deadline_ms=250))
            expired = reply.get("error_kind") == "deadline" or reply.get("error") == "deadline exceeded"
            assert expired or reply.get("ok") == expected, reply
            return {"id": ident, "scheduled_s": at, "submitted_s": start - begin, "expired": expired,
                    "release_state": reply.get("release_state", "completed"),
                    "first_dispatch_ms": reply.get("first_dispatch_ms"), "work_ms": reply.get("work_ms"),
                    "phases": [step["phase"] for step in reply.get("trace", [])],
                    "dispatch_budgets": [
                        {"workspace_mib": step["reserved_work_mib"], "tier": step.get("execution_tier")}
                        for step in reply.get("trace", []) if "reserved_work_mib" in step
                    ],
                    "elapsed_ms": (time.monotonic() - start) * 1000}

        outcomes = []
        with ThreadPoolExecutor(self.deadline_burst) as clients:
            for index, at in enumerate(range(4, int(duration), 11)):
                if self.stopped.wait(max(0, begin + at - time.monotonic())):
                    break
                ids = [f"deadline-{index}"] if self.deadline_burst == 1 else [
                    f"deadline-{index}-{n}" for n in range(self.deadline_burst)]
                pending = [clients.submit(issue, ident, at) for ident in ids]
                outcomes.extend(f.result() for f in pending)
        return outcomes

    def group_pss_kib(self):
        # The service starts in its own process group, including model workers and probe children.
        total = 0
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = stat.read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) != self.server_pid:
                    continue
                for line in (stat.parent / "smaps_rollup").read_text().splitlines():
                    if line.startswith("Pss:"):
                        total += int(line.split()[1])
                        break
            except (FileNotFoundError, ProcessLookupError):
                continue
        return total

    def sample(self):
        peak = Counter()
        seen_low = Counter()
        session_peak = Counter()
        deadline_samples = []
        checks = 0
        peak_pss = pss_samples = 0
        next_pss = 0
        while not self.stopped.is_set():
            sample = call(self.sock, {"resources": True})
            if sample["deadlines"]:
                deadline_samples.append({key: sample[key] for key in ("deadlines", "domains", "owners")})
            per_plan = defaultdict(Counter)
            sessions = Counter()
            for owner in sample["owners"]:
                plan = owner["plan"]
                per_plan[plan].update(owner["reserved_mib"])
                if owner["kind"] == "session":
                    sessions[plan] += 1
            for domain, row in sample["domains"].items():
                reserved = sum(usage[domain] for usage in per_plan.values())
                assert reserved == row["reserved_mib"] <= row["limit_mib"], (
                    domain,
                    row,
                )
                peak[domain] = max(peak[domain], reserved)
                limit = HOST_LIMIT if domain == "cpu:0" else GPU_LIMIT
                if row["observed_free_mib"] == limit:
                    seen_low[domain] += 1
            for plan, usage in per_plan.items():
                session_peak[plan] = max(session_peak[plan], sessions[plan])
                if self.fixed:
                    assert sessions[plan] <= 1 and all(
                        n <= self.shares[plan][d] for d, n in usage.items()
                    ), (plan, usage)
            if time.monotonic() >= next_pss:
                peak_pss = max(peak_pss, self.group_pss_kib())
                pss_samples += 1
                next_pss = time.monotonic() + 1
            checks += 1
            self.stopped.wait(0.10)
        return {
            "samples": checks,
            "deadline_samples": deadline_samples,
            "peak_reserved_mib": peak,
            "max_sessions": session_peak,
            "low_samples": seen_low,
            "host_group_peak_pss_kib": peak_pss,
            "pss_samples": pss_samples,
        }

    def cancel_requests(self, begin, duration):
        records = []
        for i, at in enumerate(range(2, int(duration), 11)):
            if self.stopped.wait(max(0, begin + at - time.monotonic())):
                break
            ident = f"cancel-{i}"
            job = chat(
                ident, "List the first one hundred integers, one per line.", 180, 12
            )
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(45)
                conn.connect(str(self.sock))
                conn.sendall((json.dumps({"submit": job}) + "\n").encode())
                with conn.makefile() as stream:
                    assert json.loads(stream.readline()).get("accepted")
                    self.stopped.wait(max(0, begin + at + 0.22 - time.monotonic()))
                    before = call(self.sock, {"resources": True})["owners"]
                    start = time.monotonic()
                    assert call(self.sock, {"cancel": ident}).get("cancel_requested")
                    assert (
                        json.loads(stream.readline()).get("error_kind") == "cancelled"
                    )
                    ms = (time.monotonic() - start) * 1000
                    after = call(self.sock, {"resources": True})["owners"]
                    assert all(r.get("request") != ident for r in after)
                    records.append(
                        {
                            "id": ident,
                            "held_session": any(
                                r.get("request") == ident for r in before
                            ),
                            "cancel_to_terminal_ms": ms,
                        }
                    )
        return records

    def finish(self):
        cancelled = self.cancels.result()
        deadlines = self.deadlines.result()
        self.stopped.set()
        data = self.monitor.result()
        assert len(data["low_samples"]) == 2, data
        assert all(
            r["kind"] == "resident"
            for r in call(self.sock, {"resources": True})["owners"]
        )
        # A FIFO journal marker makes the measurements independent of background writer lag.
        assert "error" in call(self.sock, {"id": "end-marker", "task": "no-such-task"})
        due = time.monotonic() + 5
        while True:
            rows = [
                json.loads(line)
                for line in journal_path(self.logs).read_text().splitlines()
            ]
            if any(r["fields"].get("request_id") == "end-marker" for r in rows):
                break
            if time.monotonic() > due:
                raise RuntimeError("missing end-of-run journal marker")
            time.sleep(0.02)
        assert list(self.logs.glob("*.jsonl")) == [journal_path(self.logs)], "journal rotated before collection"
        status = call(self.sock, {"observability": True})
        assert (
            status["queue_dropped"] == status["write_failed"] == status["oversize"] == 0
        ), status
        activity = defaultdict(Counter)
        receipts = []
        for r in rows:
            if r["time_us"] < self.wall_start or r["event"] != "worker_command":
                continue
            fields = r["fields"]
            op = fields["op"]
            if op in (
                "load",
                "unload",
                "renew_resident",
                "revoke_pool",
                "grow_cache",
                "trim_weights",
                "trim_memory",
                "export",
                "restore",
            ):
                receipts.append({
                    "elapsed_ms": (r["time_us"] - self.wall_start) / 1000,
                    **{key: fields[key] for key in ("op", "domain", "requested_mib", "released_mib",
                                                    "granted_mib", "revoked_mib", "status", "duration_us")
                       if key in fields},
                    "model": fields["instance"]["model"],
                })
                bucket = activity[fields["instance"]["model"]]
                bucket[op + "_calls"] += 1
                bucket[op + "_us"] += fields["duration_us"]
                for key in ("released_mib", "revoked_mib", "granted_mib"):
                    bucket[key] += fields.get(key, 0)
        return {
            "ledger": data,
            "memory_activity": activity,
            "memory_receipts": receipts,
            "timed_admission": [
                dict(elapsed_ms=(r["time_us"] - self.wall_start) / 1000, **r["fields"])
                for r in rows if r["event"] == "timed_admission" and r["time_us"] >= self.wall_start
            ],
            "cancelled": cancelled,
            "decision_deadline_ms": 250,
            "deadline_results": deadlines,
            "limits_mib": self.limits,
            "shares_mib": self.shares,
            "fixed_sessions": self.fixed,
        }

    def stop(self):
        self.stopped.set()
        self.threads.shutdown()


def trial(catalog, wav, clips, mode, capacity_catalog=None, engine=ROOT / "target/release/muxrt", deadline_burst=1):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        catalog_bytes = catalog.read_bytes()
        config = json.loads(catalog_bytes)
        # The comparison varies session admission only. Both modes can trim their own resident pools.
        baseline_bytes = capacity_catalog.read_bytes() if capacity_catalog else None
        baseline = json.loads(baseline_bytes) if baseline_bytes is not None else None
        pressure = Pressure(folder, config, mode == "fixed", baseline, deadline_burst)
        manifest = folder / "catalog.json"
        manifest.write_text(json.dumps(config))
        result = replay(
            manifest, wav, clips, "interactive", engine.resolve(), pressure
        )
        result["catalog_sha256"] = hashlib.sha256(catalog_bytes).hexdigest()
        if baseline_bytes is not None:
            result["capacity_catalog_sha256"] = hashlib.sha256(baseline_bytes).hexdigest()
        arrivals = sorted(
            (kind, r["scheduled_ms"])
            for kind, rows in result["requests"].items()
            for r in rows
        )
        result["arrival_sha256"] = hashlib.sha256(
            json.dumps(arrivals).encode()
        ).hexdigest()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--mode", choices=["fixed", "dynamic"], required=True)
    parser.add_argument("--capacity-catalog", type=Path, help="derive identical whole-machine limits from a reference catalog")
    parser.add_argument("--engine", type=Path, default=ROOT / "target/release/muxrt")
    parser.add_argument("--deadline-burst", type=int, default=1, help="simultaneous timed decisions per arrival")
    args = parser.parse_args()
    if args.deadline_burst < 1:
        parser.error("--deadline-burst must be positive")
    args.output.write_text(
        json.dumps(
            trial(args.catalog, args.wav, args.clips, args.mode, args.capacity_catalog, args.engine, args.deadline_burst),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
