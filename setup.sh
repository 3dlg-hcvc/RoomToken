#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$repo_dir"
venv_dir=${ROOMTOKEN_VENV:-"$repo_dir/.venv"}
venv_python="$venv_dir/bin/python"

supports_roomtoken() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null
}

if [[ ! -x "$venv_python" ]]; then
    python_bin=${ROOMTOKEN_PYTHON:-}
    if [[ -z "$python_bin" ]]; then
        for candidate in python3.12 python3.11 python3; do
            if supports_roomtoken "$candidate"; then
                python_bin=$candidate
                break
            fi
        done
    fi
    if [[ -z "$python_bin" ]] || ! supports_roomtoken "$python_bin"; then
        echo 'Install Python 3.11 or newer with venv support, or set ROOMTOKEN_PYTHON to its executable.' >&2
        exit 1
    fi
    "$python_bin" -m venv "$venv_dir"
elif ! supports_roomtoken "$venv_python"; then
    printf 'The environment at %s requires Python 3.11 or newer. Choose another path with ROOMTOKEN_VENV.\n' "$venv_dir" >&2
    exit 1
fi

"$venv_python" -m pip install --requirement requirements.txt --editable .
"$venv_python" -m pip check
"$venv_python" -c 'from scripts import evaluate, export_scenestate, inference, preprocess, train, visualize_processed'

printf '\nRoomToken is ready. Activate the environment with:\n  source %q\n' "$(cd -- "$venv_dir" && pwd)/bin/activate"
