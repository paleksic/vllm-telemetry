#!/usr/bin/env bash
# Install vLLM into a venv on the pod and download the pinned model revision.
# --dcgm also installs DCGM (the owner's exception to the no-system-install rule, for the pod).
# --setup-dir DIR keeps the install output in DIR/install.log and records the machine in DIR.
# Usage: serving/install.sh [--dcgm] [--setup-dir DIR]
set -euo pipefail

source "$(dirname "$0")/runtime.env"

dcgm=no
setup=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dcgm) dcgm=yes; shift ;;
    --setup-dir) setup="$2"; shift 2 ;;
    *) echo "usage: serving/install.sh [--dcgm] [--setup-dir DIR]" >&2; exit 64 ;;
  esac
done
if [[ -n "$setup" ]]; then mkdir -p "$setup"; fi

# logged FILE COMMAND...: run the command; with --setup-dir its output also goes to DIR/FILE.
logged() {
  local file="$1"
  shift
  if [[ -n "$setup" ]]; then "$@" 2>&1 | tee -a "$setup/$file"; else "$@"; fi
}

install_vllm() {
  command -v uv > /dev/null || python3 -m pip install uv
  uv venv --python 3.12 "$venv"
  uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
  HF_HOME="$hf_home" "$venv/bin/hf" download "$model" --revision "$revision"
}

install_dcgm() {
  # The package follows the CUDA major version of the driver; the old packages would conflict.
  local cuda old
  cuda=$(nvidia-smi -q | sed -E -n 's/CUDA Version[ :]+([0-9]+)[.].*/\1/p' | head -n 1)
  for old in datacenter-gpu-manager datacenter-gpu-manager-config; do
    if dpkg --list "$old" > /dev/null 2>&1; then apt-get purge --yes "$old"; fi
  done
  apt-get update
  apt-get install --yes --install-recommends "datacenter-gpu-manager-4-cuda$cuda"
}

# capture FILE COMMAND...: raw output to DIR/FILE, exit status to DIR/capture.log; never stops.
capture() {
  local file="$1" status=0
  shift
  "$@" > "$setup/$file" 2>&1 || status=$?
  printf '%s exit status %s (%s) -> %s\n' "$(date -u +%FT%TZ)" "$status" "$*" "$setup/$file" \
    >> "$setup/capture.log"
}

python_facts='
import importlib.metadata as metadata, sys, torch
print("python", sys.version.replace("\n", " "))
for name in ("vllm", "flashinfer-python", "nvidia-nccl-cu13", "nvidia-ml-py", "triton",
             "setproctitle"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"{name}: not installed")
print("torch.__version__", torch.__version__)
print("torch.version.cuda", torch.version.cuda)
print("torch.cuda.nccl.version()", torch.cuda.nccl.version())
count = torch.cuda.device_count()
print("torch.cuda.device_count()", count)
for a in range(count):
    for b in range(count):
        if a != b:
            peer = torch.cuda.can_device_access_peer(a, b)
            print(f"torch.cuda.can_device_access_peer({a}, {b})", peer)
'

tools=(nvcc nsys gcc g++ make git pidstat py-spy ps pgrep curl rsync tmux uv nvidia-smi dcgmi
       nv-hostengine)
which_tools='for tool; do
  printf "%s: %s\n" "$tool" "$(command -v "$tool" || echo "not on PATH")"
done'

capture_machine() {
  local limits="--query-gpu=index,uuid,pci.bus_id,name,power.limit,enforced.power.limit"
  limits+=",power.default_limit,power.min_limit,power.max_limit,memory.total"
  capture nvidia_smi.txt nvidia-smi
  capture gpu_q.xml nvidia-smi -q -x
  capture help_query_gpu.txt nvidia-smi --help-query-gpu
  capture help_query_compute_apps.txt nvidia-smi --help-query-compute-apps
  capture help_topo.txt nvidia-smi topo -h
  capture help_nvlink.txt nvidia-smi nvlink -h
  capture topo_m.txt nvidia-smi topo -m
  capture topo_p2p.txt nvidia-smi topo -p2p rwnap
  capture nvlink_status.txt nvidia-smi nvlink --status
  capture nvlink_capabilities.txt nvidia-smi nvlink -c
  capture nvlink_errors.txt nvidia-smi nvlink -e
  capture nvlink_throughput.txt nvidia-smi nvlink -gt d
  capture gpu_limits.csv nvidia-smi "$limits" --format=csv
  capture compute_apps.csv nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
  capture shm_df.txt df --block-size=1 /dev/shm
  capture shm_ls.txt ls -la /dev/shm
  capture caps.txt grep '^Cap' /proc/self/status
  capture cgroup.txt grep -H . /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max
  capture nproc.txt nproc
  capture dmesg_tail.txt bash -o pipefail -c 'dmesg | tail -n 20'
  capture volume_df.txt df -h "$volume"
  capture tools.txt bash -c "$which_tools" _ "${tools[@]}"
  capture nvcc_version.txt nvcc --version
  capture nccl_h.txt find "$venv" /usr/include /usr/local -name nccl.h
  capture libnccl.txt find "$venv" /usr/lib /usr/local -name 'libnccl.so*'
  capture python3_version.txt python3 --version
  capture pip_freeze.txt uv pip freeze --python "$venv/bin/python"
  capture python_facts.txt "$venv/bin/python" -I -c "$python_facts"
  if [[ "$dcgm" == yes ]]; then capture dcgm_version.txt dcgmi --version; fi
}

logged install.log install_vllm
if [[ "$dcgm" == yes ]]; then logged dcgm_install.log install_dcgm; fi
if [[ -n "$setup" ]]; then capture_machine; fi
