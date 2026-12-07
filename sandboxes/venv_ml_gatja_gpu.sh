#!/usr/bin/env bash

# Script that sets up a virtual env in $CF_VENV_BASE.
# For more info on functionality and parameters, see the generic setup script _setup_venv.sh.

action() {
    local shell_is_zsh="$( [ -z "${ZSH_VERSION}" ] && echo "false" || echo "true" )"
    local this_file="$( ${shell_is_zsh} && echo "${(%):-%x}" || echo "${BASH_SOURCE[0]}" )"
    local this_dir="$( cd "$( dirname "${this_file}" )" && pwd )"

    # set variables and source the generic venv setup
    export CF_SANDBOX_FILE="${CF_SANDBOX_FILE:-${this_file}}"
    export CF_VENV_NAME="$( basename "${this_file%.sh}" )"
    export CF_VENV_REQUIREMENTS="${this_dir}/ml_gatja_gpu.txt"

    source "${CF_BASE}/sandboxes/_setup_venv.sh" "$@"
}
action "$@"

# NVIDIA CUDA-Libs aus tensorflow[and-cuda] auf den Library-Pfad legen
export LD_LIBRARY_PATH="$(python -c "import os,nvidia; d=os.path.dirname(nvidia.__file__); print(':'.join(os.path.join(d,s,'lib') for s in os.listdir(d) if os.path.isdir(os.path.join(d,s,'lib'))))" 2>/dev/null)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
