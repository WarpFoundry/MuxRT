"""Compare every FP32 latent from two source trees using temporary instrumented builds."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


# Insert only into a private source copy, before finish converts or releases the latent.
HOOK = """
    {
        std::vector<float> raw(elements);
        check(cudaMemcpy(raw.data(),result.data(),latent_bytes,cudaMemcpyDeviceToHost));
        std::ofstream trace(TRACE_PATH, std::ios::binary | std::ios::app);
        REQUEST_KEY
        trace.write(reinterpret_cast<const char*>(&pos), sizeof(pos));
        trace.write(reinterpret_cast<const char*>(raw.data()), latent_bytes);
        require(bool(trace), "failed to write test latent");
    }
"""


def instrument(source, scratch, *, keyed=False):
    folder = scratch/"extensions/ddpm-cuda"
    shutil.copytree(source/"extensions/ddpm-cuda", folder)
    common = source/"extensions/cuda-common"
    if common.is_dir():
        (folder.parent/"cuda-common").symlink_to(common.resolve(), target_is_directory=True)
    (scratch/"src").symlink_to((source/"src").resolve(), target_is_directory=True)
    worker = folder/"worker.cu"
    code = worker.read_text()
    marker = "    if (pos+1<input.at(\"steps\").get<unsigned>()) {"
    if code.count(marker) != 1:
        raise ValueError("expected exactly one DDPM finish hook")
    trace = scratch/"latents"
    key = """const uint64_t seed=input.at("seed").get<uint64_t>();
        trace.write(reinterpret_cast<const char*>(&seed),sizeof(seed));""" if keyed else ""
    hook = HOOK.replace("REQUEST_KEY", key)
    worker.write_text(code.replace(marker, hook.replace("TRACE_PATH", json.dumps(str(trace)))+marker))
    subprocess.run(["sh", "extensions/ddpm-cuda/build.sh", scratch], cwd=scratch, check=True)
    return scratch/"ddpm", trace


def hashes(trace, steps):
    size = 3072*4
    data = trace.read_bytes()
    if len(data) != (8+size)*sum(steps):
        raise ValueError("missing or extra latent data")
    result = []
    at = 0
    for count in steps:
        samples = []
        for position in range(count):
            if int.from_bytes(data[at:at+8], "little") != position:
                raise ValueError("unexpected latent position")
            at += 8
            samples.append(hashlib.sha256(data[at:at+size]).hexdigest())
            at += size
        result.append(samples)
    return result


def main():
    from denoise_plan import run, requests
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "checkpoint", "baseline_source", "candidate_source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--baseline-descriptor", type=Path)
    parser.add_argument("--candidate-descriptor", type=Path)
    args = parser.parse_args()
    jobs = requests()
    steps = [job["input"]["steps"] for job in jobs]
    with tempfile.TemporaryDirectory() as tmp:
        controls = []
        for i, source in enumerate([args.baseline_source, args.candidate_source]):
            root = Path(tmp)/str(i)
            if i and args.baseline_source.resolve() == source.resolve():
                # Reuse the exact instrumented binary and reset its private output.
                trace.unlink()
            else:
                package, trace = instrument(source, root)
            descriptor = args.candidate_descriptor if i else args.baseline_descriptor
            if descriptor or (i and args.baseline_descriptor):
                shutil.copyfile(descriptor or source/"extensions/ddpm-cuda/plugin.json", package/"plugin.json")
            # The service can interleave requests. Validate the ordered SDK trace
            # separately and compare the service as a multiset of position/hash pairs.
            run(args.host, args.checkpoint.resolve(), package, root/"run", jobs, False, None)
            stride = 8+3072*4
            half = sum(steps)*stride
            data = trace.read_bytes()
            if len(data) != 2*half:
                raise ValueError("incomplete SDK or service trace")
            service = [data[j:j+stride] for j in range(0, half, stride)]
            sdk = [data[j:j+stride] for j in range(half, 2*half, stride)]
            if sorted(service) != sorted(sdk):
                raise ValueError("service and SDK latent tensors differ")
            trace.write_bytes(data[half:])
            controls.append(hashes(trace, steps))
        if controls[0] != controls[1]:
            raise ValueError("FP32 latent mismatch across builds")
        print(json.dumps(controls[0], indent=2))


if __name__ == "__main__":
    main()
