#!/bin/sh
# Check tracked inputs, including helpers that may never run during a CPU build.
set -eu
if git ls-files | grep -Ei '(^|/)(__pycache__|\.venv|pyproject\.toml|requirements[^/]*\.txt|Pipfile|uv\.lock)(/|$)|\.(py[coiw]?|ipynb|whl)(\.|$)'; then
    echo 'Unexpected interpreter package or source in native workspace' >&2
    exit 1
fi
if git grep -nIE '(^|[^[:alnum:]_])(python([23]([.][0-9]+)?)?|pip[23]?|pyo3|libpython|Py_Initialize)([^[:alnum:]_]|$)|actions/setup-python' -- \
    '*.rs' '*.c' '*.cpp' '*.h' '*.hpp' '*.cu' '*.cuh' '*.toml' '*.sh' '.github/workflows/*' \
    ':!.github/scripts/check-native.sh' ':!.github/scripts/smoke-release.sh'; then
    echo 'Unexpected interpreter dependency in native code or tooling' >&2
    exit 1
fi
