"""Build an isolated NVFP4 worker matching the observed two-request token budget."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from rms_trees import replace, variant
from rms_oracle import ROOT, separate_prefill


def build(folder, binary, cap):
    plugin = folder/"extensions/dense-cuda"
    shutil.copytree(ROOT/"extensions/dense-cuda", plugin)
    header = plugin/"full_window.cuh"
    header.write_text(variant(separate_prefill(header.read_text()), 16, 16 if cap == 320 else 8, True))
    for directory in ("src/platform", "src/plugins/devices"):
        link = folder/directory
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(ROOT/directory, target_is_directory=True)
    include = Path("src/plugins/llm/execution/native/include")
    shutil.copytree(ROOT/include, folder/include)
    generation = folder/include/"muxrt/generation.hpp"
    mark = "const auto turns = 1 + (left - 1) / chunk_;"
    generation.write_text(replace(generation.read_text(), mark, f"""if (mixed_ && chunk_ == {cap})
                return std::min<uint32_t>(left, chunk_-1);
            {mark}"""))
    (folder/"bin").mkdir()
    shutil.copy2(binary, folder/"bin/muxrt")
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=folder, check=True)
    finally:
        for directory in ("src/platform", "src/plugins/devices"):
            (folder/directory).unlink()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cap", type=int, choices=(128, 320))
    args = parser.parse_args()
    args.output.mkdir()
    build(args.output.resolve(), args.binary, args.cap)
