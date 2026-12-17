"""Measure serial client stalls while a second worker starts on the same CUDA queue."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from client_burst import memory_samples
from live_kv import digest
from prefix_groups import trial
from terminal_attention import jobs

ORDER = ("previous", "candidate", "candidate", "previous")
COUNT = 65


def loads(path):
    result = {}
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            if row["event"] == "instance_loaded":
                f = row["fields"]
                model = f["instance"]["model"]
                if model in result:
                    raise ValueError("worker reloaded")
                result[model] = [row["time_us"]-f["duration_us"], row["time_us"]]
    return result


def send(proc, model, i):
    request = jobs(model, (641,), i, 1)
    request[0]["id"] = str(i)
    sample = trial(proc, request)
    row, = sample["rows"]
    turn, = row["trace"]
    token, = row["tokens"]
    if (turn["phase"] != "prefill" or turn["batch_width"] != 1 or turn["tokens"] != 1
            or turn["resources"]["cached_tokens"] != 641 or not turn["plan"].startswith(model+"@")):
        raise ValueError("unexpected execution")
    return dict(ns=sample["ns"], token=token, turn_ms=turn["ms"])


def run(host, config, models, budget, installed):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"catalog.json"
        log = Path(tmp)/"muxrt.jsonl"
        path.write_text(json.dumps(config))
        env = dict(os.environ, MUXRT_LOG_DIR=tmp, MUXRT_CACHE=tmp, MUXRT_POLICY="interactive")
        if installed:
            subprocess.run([host, "prepare", path, config["prewarm"][1]], check=True,
                           stdout=subprocess.DEVNULL, env=dict(env, MUXRT_LOG_DIR=tmp+"/setup"))
        result = {"prepared": {}}
        with subprocess.Popen([host, "run", path], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=env, start_new_session=True) as proc:
            with memory_samples(proc, result, budget):
                rows = [send(proc, models[0], i) for i in range(COUNT)]
                # Do not wake the dispatcher with an inspection or demand load.
                timeout = monotonic()+10
                while len(loads(log)) != 2:
                    if monotonic() >= timeout:
                        raise ValueError("peer load did not complete after client went idle")
                    sleep(.025)
                print('{"instances":true}', file=proc.stdin, flush=True)
                state = json.loads(proc.stdout.readline())["instances"]
                peer = next(v for k, v in state.items() if k.startswith(models[1]+"@"))
                result["prewarm"] = peer["lifecycle"]["prewarm"]["status"]
                rows.append(send(proc, models[1], COUNT))
            proc.stdin.close()
            if proc.wait():
                raise ValueError("service exited unsuccessfully")
        for line in log.read_text().splitlines():
            event = json.loads(line)
            f = event["fields"]
            if event["event"] == "artifacts_prepared" and f["success"]:
                result["prepared"][f["plan"].split("@")[0]] = event["time_us"]
            if event["event"] == "request_result":
                row = rows[int(f["request_id"])]
                row.update(finish_us=event["time_us"], elapsed_ms=f["elapsed_ms"],
                           wait_ms=f["first_dispatch_ms"], status=f["status"])
        return dict(result, loads=loads(log), rows=rows)


def collect(previous, candidate, catalog, worker, installed=False):
    config = json.loads(catalog.read_text())
    plans = config["plans"]
    if len(plans) != 2 or plans[0]["compute"] != plans[1]["compute"] or not plans[0]["compute"]:
        raise ValueError("two plans sharing a queue required")
    budget, = [v for k,v in config["devices"].items() if k.startswith("cuda:")]
    data = dict(previous=digest(previous), candidate=digest(candidate), catalog=digest(catalog),
                peer_installed=installed, worker=digest(worker), models=[p["model"] for p in plans], runs=[])
    for p in plans:
        p["release"]["worker"].update(source=str(worker.resolve()), sha256=data["worker"])
    for direction in (1, -1):
        config["prewarm"] = [p["id"] for p in plans[::direction]]
        models = data["models"][::direction]
        for arm in ORDER:
            row = run(previous if arm == "previous" else candidate, config, models, budget, installed)
            data["runs"].append(dict(row, arm=arm, models=models))
            print(arm, models[0], row["prewarm"], flush=True)
    return data


def verify(data):
    if len(set(data["models"])) != 2 or len(data["models"]) != 2 or data["previous"] == data["candidate"]:
        raise ValueError("invalid comparison")
    if type(data["peer_installed"]) is not bool:
        raise ValueError("missing installation condition")
    print("foreground arm order first_ms max_follow_ms max_wait_ms overlap_ms "
          "start_from_last_ms load_ms peak_mib ready_from_first_ms")
    ref = {}
    for i, (arm, s) in enumerate(zip(ORDER*2, data["runs"], strict=True)):
        models = data["models"][::1 if i<4 else -1]
        m, peer = models
        mem = s["gpu_memory"]
        if (s["models"] != models or arm != s["arm"] or s["prewarm"] != "ready"
                or set(s["loads"]) != set(models) or len(s["rows"]) != COUNT+1
                or mem["budget_mib"] != data["runs"][0]["gpu_memory"]["budget_mib"]
                or not mem["active_samples"] or not 0 < mem["peak_bytes"] <= mem["budget_mib"]*2**20):
            raise ValueError("missing background start or incompatible service run")
        start, end = s["loads"][peer]
        first, *rest, final = s["rows"]
        fg_start, fg_end = s["loads"][m]
        if not (set(s["prepared"]) == set(models)
                and s["prepared"][m] <= fg_start < fg_end <= first["finish_us"]
                and s["prepared"][peer] <= start < end < final["finish_us"]
                and (fg_end <= start or end <= fg_start)):
            raise ValueError("unexpected load order")
        for j, row in enumerate(s["rows"]):
            key = m, j
            if (row["status"] != "completed" or type(row["token"]) is not int or row["token"] < 0
                    or ref.setdefault(key, row["token"]) != row["token"]
                    or not 0 <= row["wait_ms"] < row["elapsed_ms"]
                    or not 0 < row["turn_ms"] <= row["elapsed_ms"] or row["ns"] <= 0
                    or (j and row["finish_us"] <= s["rows"][j-1]["finish_us"])):
                raise ValueError("changed token, clock or work")
        worst = max(rest, key=lambda r: r["wait_ms"])
        accepted = worst["finish_us"] - worst["elapsed_ms"]*1000
        overlap = max(0, min(end, accepted+worst["wait_ms"]*1000)-max(start, accepted))
        gap = (start-rest[-1]["finish_us"])/1000
        peak = max(r["ns"] for r in rest)/1e6
        print(m, arm, "peer_first" if end <= fg_start else "foreground_first", *(round(v,2) for v in (first["ns"]/1e6, peak, worst["wait_ms"],
              overlap/1000, gap, (end-start)/1000, mem["peak_bytes"]/2**20,
              (end-first["finish_us"])/1000)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--run", nargs=4, type=Path, metavar=("PREVIOUS", "CANDIDATE", "CATALOG", "WORKER"))
    cli.add_argument("--peer-installed", action="store_true")
    args = cli.parse_args()
    if args.run:
        args.output.write_bytes(gzip.compress(json.dumps(collect(*args.run, installed=args.peer_installed)).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
