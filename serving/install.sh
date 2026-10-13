#!/usr/bin/env bash
# Install vLLM into a venv on the pod and download the pinned model revision.
# Usage: serving/install.sh
set -euo pipefail

source "$(dirname "$0")/runtime.env"

command -v uv > /dev/null || python3 -m pip install uv
uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
HF_HOME="$hf_home" "$venv/bin/hf" download "$model" --revision "$revision"
