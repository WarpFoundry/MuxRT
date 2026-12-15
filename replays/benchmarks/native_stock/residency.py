"""Drive automatic idle retirement and cold re-entry on a single CUDA device."""
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

from tokenizers import Tokenizer

from agent_mix import EVIDENCE, MODELS, fixtures, prepare
from paired import Monitor
from omni_bench import make_prompt, PROMPT, RED
from whisper_reference import audio


SMALL, OMNI = "Qwen3-0.6B", "Qwen2.5-Omni-3B"


def deployment(binary, models, directory):
    source = directory/"deploy.json"
    if not source.exists():
        source = prepare(binary, models, directory)
    config = json.loads(source.read_text())
    config["evict_idle_fixed"] = True
    for model in [SMALL, OMNI]:
        target = directory/model
        if not target.exists():
            subprocess.run([binary, "import", models/model, target], check=True, stdout=subprocess.DEVNULL)
        config["models"].append(dict(path=model+"/package", device="gpu", prewarm=model == SMALL))
    dest = directory/"residency.json"
    dest.write_text(json.dumps(config))
    return dest


def main(binary, models, wav, ref, directory, catalog=None):
    deploy = catalog or deployment(binary, models, directory)
    cases, validate = fixtures(models, wav, ref)
    with gzip.open(EVIDENCE/"native-multi"/SMALL/"a1.json.gz") as stream:
        run = json.load(stream)
    sample = next(row for row in run["rows"] if row["repeat"] == -1)
    cases["small"] = [("generate", dict(input_ids=run["prompts"][sample["id"]], max_new_tokens=8),
                       sample["tokens"][:8])]
    profile = json.loads((binary.parents[1]/"plugins/omni/plugin.json").read_text())
    tokenizer = Tokenizer.from_file(str(models/OMNI/"tokenizer.json"))
    media = dict(pcm=audio(wav)[:128000], rgb=RED)
    prompt = make_prompt(profile, PROMPT, media)
    cases["omni"] = [("generate", dict(
        input_ids=tokenizer.encode(prompt, add_special_tokens=False).ids, max_new_tokens=32,
        stop_ids=[tokenizer.token_to_id(s) for s in profile["stops"]],
        attachments={k:base64.b64encode(v).decode() for k,v in media.items()}), None)]
    names = dict(MODELS, small=SMALL, omni=OMNI)
    warm = set(names.values()) - {OMNI}
    rows = []
    monitor = Monitor()
    grants, activations = {}, []
    launched = perf_counter()
    with subprocess.Popen([binary, "run", deploy], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, start_new_session=True) as proc:
        def read_bytes():
            # Linux charges exited children to the waiting service. Add its
            # live workers after each reply, outside the timed request.
            root = Path(f"/proc/{proc.pid}")
            children = set()
            for path in (root/"task").glob("*/children"):
                try:
                    children.update(path.read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
            total = 0
            for pid in [*children, str(proc.pid)]:
                try:
                    lines = Path(f"/proc/{pid}/io").read_text().splitlines()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                total += int(dict(line.split(": ") for line in lines)["read_bytes"])
            return total

        def call(command):
            print(json.dumps(command), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

        previous = {}

        def snapshot():
            state = call(dict(instances=True))["instances"]
            summary = {}
            for key, value in state.items():
                name = key.split("@")[0]
                summary[name] = value["state"]
                changed = previous.get(name) != value["state"]
                if changed:
                    previous[name] = value["state"]
                    warmup = (value.get("lifecycle") or {}).get("prewarm")
                    print(name, value["state"], str(warmup)[:250], file=sys.stderr, flush=True)
                if value["state"] == "ready":
                    fixed = value["load_report"]["fixed_memory"]
                    receipt = fixed["receipt"]
                    grant = receipt["peak_mib"]
                    if receipt["driver_mib"] > grant or grants.setdefault(name, grant) != grant:
                        raise ValueError(f"invalid or changed activation grant for {name}")
                    margin, = fixed["unbacked_mib"].values()
                    if margin != grant - receipt["driver_mib"]:
                        raise ValueError(f"incorrect physical headroom for {name}")
                    if changed:
                        activations.append(dict(model=name, driver_mib=receipt["driver_mib"],
                                                unbacked_mib=margin))
            return summary

        def residents(state):
            return {name for name, status in state.items() if status == "ready"}

        def infer(role):
            task, payload, expected = cases[role][0]
            before = read_bytes()
            start = perf_counter()
            result = call(dict(model=names[role], id=str(len(rows)), task=task, input=payload))["ok"]
            seconds = perf_counter()-start
            if role == "omni":
                output = tokenizer.decode(result["token_ids"], skip_special_tokens=True)
                if "red" not in output.lower() or not any(w in output.lower() for w in ("speech", "speaking")):
                    raise ValueError(output)
            else:
                output = validate(role, result, expected)
            state = snapshot()
            sampled = monitor.sample(proc.pid)/2**20
            if not 0 < sampled <= sum(grants[n] for n in residents(state)):
                raise ValueError(f"device usage outside ready grants {sampled} {state}")
            rows.append(dict(model=names[role], seconds=seconds, output=output,
                             state=state, sampled_mib=sampled, read_bytes=read_bytes()-before))
            print(role, round(seconds, 3), sorted(residents(state)), file=sys.stderr, flush=True)
            return state

        end = perf_counter()+90
        initial = snapshot()
        while residents(initial) != warm:
            if perf_counter() >= end or "backoff" in initial.values():
                raise RuntimeError(f"failed to warm five models {initial}")
            sleep(.1)
            initial = snapshot()
        ready_seconds = perf_counter() - launched
        ready_read_bytes = read_bytes()
        for role in cases:
            if role != "omni":
                infer(role)
        displaced = infer("omni")
        retired = warm - residents(displaced)
        if OMNI not in residents(displaced) or not retired:
            raise ValueError("expected eviction on this device")
        infer("omni")
        if rows[-1]["output"] != rows[-2]["output"]:
            raise ValueError("cold and warm Omni differ")
        # Touch residents first so the now-idle Omni can retire as old work returns.
        for role in sorted((r for r in cases if r != "omni"), key=lambda r: names[r] in retired):
            final = infer(role)
        if residents(final) != warm:
            raise ValueError(f"initial working set did not return {final}")
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("service failed")
    workers = {name: sha256((directory/name/"package/worker").read_bytes()).hexdigest()
               for name in names.values()}
    print(json.dumps(dict(initial=initial, ready_seconds=ready_seconds, ready_read_bytes=ready_read_bytes,
                          resolved=catalog is not None,
                          grants_mib=grants, retired=sorted(retired), rows=rows,
                          workers=workers, activations=activations,
                          binary_sha256=sha256(binary.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
