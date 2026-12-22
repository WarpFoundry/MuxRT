#!/bin/bash
# No arguments checks the repository. A directory checks the staged Linux package.
set -euo pipefail
names='(^|/)(__pycache__|\.venv|pyvenv\.cfg|pyproject\.toml|requirements[^/]*\.txt|Pipfile(\.lock)?|uv\.lock|poetry\.lock|site-packages|dist-packages|[^/]+\.(dist|egg)-info|libpython[^/]*|python[23]?([.][0-9]+)?)(/|$)|\.(py[coiwxz]?|pxd|ipynb|whl|egg)(\.|$)'
tools='(^|[^[:alnum:]_])(python([23]([.][0-9]+)?)?|pip[23]?|pyo3|libpython|Py_Initialize|pybind11|maturin|virtualenv|PYTHONPATH|PYTHONHOME|Python[.]h|cpython|cython)([^[:alnum:]_]|$)|actions/setup-python'
if (( $# == 0 )); then
    files=$(git ls-files --cached --others --exclude-standard)
    if grep -Ei "$names" <<<"$files"; then exit 1; fi
    # Include extensionless launchers, Makefiles and dependency lockfiles.
    if git grep --untracked -nIiE "$tools" -- \
        ':!*.md' ':!*.json' ':!*.jsonl' ':!*.gz' \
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
    elif [[ -x $file ]] && grep -iEq "$tools" "$file"; then
        echo "Unexpected interpreter in $file" >&2
        exit 1
    fi
done <<<"$files"
