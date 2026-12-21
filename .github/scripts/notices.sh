#!/bin/bash
# Preserve crate notices for the Linux build, including its build dependencies.
set -euo pipefail
echo 'MuxRT third-party notices'
echo 'The worker links the NVIDIA CUDA Runtime. NVIDIA CUDA Toolkit terms:'
echo 'https://docs.nvidia.com/cuda/eula/'
echo 'JSON for Modern C++ (MIT), Copyright 2013-2023 Niels Lohmann'
echo 'Copyright 2009 Florian Loitsch and 2008-2009 Bjoern Hoehrmann'
cat <<'MIT'
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
MIT
if [[ ${1:-} == --graph-worker ]]; then exit 0; fi
features=scheduler,native-chat
case ${1:-} in
    graph|scheduler) features=scheduler,checkpoint-providers;;
    native-text) features=scheduler,native-text;;
    scheduler,*) features=$1;;
esac
cargo metadata --locked --no-default-features --features "$features" --format-version 1 --filter-platform x86_64-unknown-linux-gnu |
  jq -r '.packages[] | select(.source != null) | [.name,.version,.manifest_path] | @tsv' |
  while IFS=$'\t' read -r name version manifest; do
    dir=${manifest%/*}
    printf '\n--- %s %s ---\n' "$name" "$version"
    found=0
    for f in "$dir"/{LICENSE*,LICENCE*,COPYING*,NOTICE*}; do
      if [[ -f $f ]]; then cat "$f"; found=1; fi
    done
    if [[ $found = 0 ]]; then echo "Missing license for $name" >&2; exit 1; fi
  done
