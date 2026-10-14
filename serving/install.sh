#!/usr/bin/env bash
# Install vLLM into a venv on the pod and download the pinned model revision.
# With --dcgm also install DCGM (the owner's exception to the no-system-install rule, for the pod).
# Usage: serving/install.sh [--dcgm]
set -euo pipefail

source "$(dirname "$0")/runtime.env"

dcgm=no
case "${1:-}" in
  "") ;;
  --dcgm) dcgm=yes ;;
  *) echo "usage: serving/install.sh [--dcgm]" >&2; exit 64 ;;
esac

command -v uv > /dev/null || python3 -m pip install uv
uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
HF_HOME="$hf_home" "$venv/bin/hf" download "$model" --revision "$revision"

if [[ "$dcgm" == yes ]]; then
  # The package follows the CUDA major version of the driver; the old packages would conflict.
  cuda=$(nvidia-smi -q | sed -E -n 's/CUDA Version[ :]+([0-9]+)[.].*/\1/p' | head -n 1)
  for old in datacenter-gpu-manager datacenter-gpu-manager-config; do
    if dpkg --list "$old" > /dev/null 2>&1; then apt-get purge --yes "$old"; fi
  done
  apt-get update
  apt-get install --yes --install-recommends "datacenter-gpu-manager-4-cuda$cuda"
fi
