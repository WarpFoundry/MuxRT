#!/bin/bash
# No arguments checks the repository. A directory checks the staged Linux package.
set -euo pipefail
names='(^|/)(__pycache__|[.]pytest_cache|[.]mypy_cache|[.]python-version|tox[.]ini|pdm[.]lock|\.venv|pyvenv\.cfg|pyproject\.toml|requirements[^/]*\.txt|Pipfile(\.lock)?|uv\.lock|poetry\.lock|site-packages|dist-packages|[^/]+\.(dist|egg)-info|libpython[^/]*|python[23]?([.][0-9]+)?)(/|$)|\.(py[cdoiwxz]?|pxd|pxi|ipynb|whl|egg)(\.|$)'
tools='(^|[^[:alnum:]_])(python([23]([.][0-9]+)?)?|pypy[23]?|pip[23]?([.][0-9]+)?|pyo3|libpython|Py_Initialize|pybind11|maturin|virtualenv|PYTHONPATH|PYTHONHOME|Python[.]h|cpython|cython)([^[:alnum:]_]|$)|actions/setup-python|[.]py[cdoiwxz]?([^[:alnum:]_]|$)'
if (( $# == 0 )); then
    files=$(git ls-files --cached --others --exclude-standard)
    if grep -Ei "$names" <<<"$files"; then exit 1; fi
    # Include extensionless launchers, Makefiles and dependency lockfiles.
    # Frozen results and the embedding corpus contain literal text, not launch settings.
    if git grep --untracked -nIiE "$tools" -- \
        ':!*.md' ':!*.gz' ':!replays/evidence/*.json' ':!replays/evidence/*.jsonl' \
        ':!replays/benchmarks/decoder_contention/long_embedding_input.json' \
        ':!.github/scripts/check-native.sh' ':!.github/scripts/smoke-release.sh'; then
        echo 'Unexpected interpreter dependency in native code or tooling' >&2
        exit 1
    else
        status=$?
        (( status == 1 )) || exit "$status"
    fi
    exit 0
fi

(( $# == 1 )) && [[ -d $1 ]] || exit 2
cd "$1"
files=$(find . -print)
if grep -Ei "$names" <<<"$files"; then exit 1; fi
# Inspect ELF metadata without executing the staged programs.
while IFS= read -r file; do
    [[ -f $file ]] || continue
    if [[ $(head -c 4 "$file" | od -An -tx1 | tr -d ' ') == 7f454c46 ]]; then
        deps=$(readelf -dW "$file")
        if grep -Ei 'NEEDED.*lib(python|torch)' <<<"$deps"; then
            echo "Unexpected runtime dependency in $file" >&2
            exit 1
        fi
    elif [[ $file == ./tokenizer.json && ! -x $file ]]; then
        # Vocabulary entries and merge pairs are data. Still inspect the
        # rest of the document, including any unfamiliar launch settings.
        metadata=$(jq -ce 'if (.model.vocab | type) == "object" and
            (.model.vocab | all(.[]; type == "number")) and
            (.model.merges | type) == "array"
            then del(.model.vocab, .model.merges) else . end' "$file")
        if grep -Ei "$tools" <<<"$metadata" >/dev/null; then
            echo "Unexpected interpreter in $file" >&2
            exit 1
        fi
    elif [[ -x $file || $file == *.json || $file == *.jsonl || $file == *.toml || $file == *.sh ]] &&
        grep -IiEq "$tools" "$file"; then
        echo "Unexpected interpreter in $file" >&2
        exit 1
    fi
done <<<"$files"
