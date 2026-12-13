#!/usr/bin/env bash
# Prepare the pod: vLLM as runtime.env's vllm_source says, the pinned model and dataset files.
# "pip" installs vllm==$vllm_version into $venv. "image" installs nothing for vLLM, which is in
# the container, and only checks that vllm_python and vllm_bin_dir have it.
# --dcgm also installs DCGM (the owner's exception to the no-system-install rule, for the pod).
# --setup-dir DIR keeps the install output in DIR/install.log and records the machine in DIR.
# --nccl-tests (needs --setup-dir) then builds NVIDIA's nccl-tests and runs all_reduce_perf on
# the idle GPUs, into DIR/nccl_tests/; run it before any server starts.
# --model REPO REVISION (repeatable) downloads these models instead of runtime.env's model: the
# ones the run configs name in [server] model and revision, and a speculative decoding drafter.
# Usage: serving/install.sh [--dcgm] [--setup-dir DIR] [--nccl-tests] [--model REPO REVISION]...
set -euo pipefail

source "$(dirname "$0")/runtime.env"

root="$(cd "$(dirname "$0")/.." && pwd)"
harness_python="$root/.venv/bin/python"  # from uv sync; it runs the harness code
usage="usage: serving/install.sh [--dcgm] [--setup-dir DIR] [--nccl-tests]"
usage+=" [--model REPO REVISION]..."
dcgm=no
models=()  # REPO REVISION pairs
nccl_tests=no
setup=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dcgm) dcgm=yes; shift ;;
    --nccl-tests) nccl_tests=yes; shift ;;
    --setup-dir) setup="$2"; shift 2 ;;
    --model)
      [[ $# -ge 3 ]] || { echo "$usage" >&2; exit 64; }
      models+=("$2" "$3"); shift 3 ;;
    *) echo "$usage" >&2; exit 64 ;;
  esac
done
if [[ "$nccl_tests" == yes && -z "$setup" ]]; then
  echo "--nccl-tests needs --setup-dir" >&2
  exit 64
fi
if [[ -n "$setup" ]]; then mkdir -p "$setup"; fi

# logged FILE COMMAND...: run the command; with --setup-dir its output also goes to DIR/FILE.
logged() {
  local file="$1"
  shift
  if [[ -n "$setup" ]]; then "$@" 2>&1 | tee -a "$setup/$file"; else "$@"; fi
}

install_pip_vllm() {
  if [[ ! -d "$venv" ]]; then uv venv --python 3.12 "$venv"; fi  # a second call keeps it
  uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
}

find_vllm='import importlib.util, sys; sys.exit(importlib.util.find_spec("vllm") is None)'

# vLLM is in the container: nothing to install, only to see that runtime.env points at it.
check_image_vllm() {
  "$vllm_python" -I -c "$find_vllm" || {
    echo "vllm_source=image: $vllm_python finds no vllm;" \
      "set vllm_python in serving/runtime.env" >&2
    exit 1
  }
  "$vllm_bin_dir/vllm" --version || {
    echo "vllm_source=image: $vllm_bin_dir/vllm --version failed;" \
      "set vllm_bin_dir in serving/runtime.env" >&2
    exit 1
  }
}

install_vllm() {
  case "$vllm_source" in
    pip | image) ;;
    *)
      echo "unknown vllm_source '$vllm_source' in serving/runtime.env; use pip or image" >&2
      exit 64
      ;;
  esac
  command -v uv > /dev/null || python3 -m pip install uv
  if [[ "$vllm_source" == pip ]]; then install_pip_vllm; else check_image_vllm; fi
  if [[ ${#models[@]} -eq 0 ]]; then models=("$model" "$revision"); fi
  local i
  for ((i = 0; i < ${#models[@]}; i += 2)); do
    HF_HOME="$hf_home" "$vllm_bin_dir/hf" download "${models[i]}" --revision "${models[i + 1]}"
  done
  HF_HOME="$hf_home" "$vllm_bin_dir/hf" download "$ultrachat_repo" "$ultrachat_file" \
    --repo-type dataset --revision "$ultrachat_revision"
  HF_HOME="$hf_home" "$vllm_bin_dir/hf" download "$magicoder_repo" "$magicoder_file" \
    --repo-type dataset --revision "$magicoder_revision"
  # wildchat_file names several files: unquoted, so that each is its own argument
  # shellcheck disable=SC2086
  HF_HOME="$hf_home" "$vllm_bin_dir/hf" download "$wildchat_repo" $wildchat_file \
    --repo-type dataset --revision "$wildchat_revision"
  HF_HOME="$hf_home" "$vllm_bin_dir/hf" download "$editpack_repo" "$editpack_file" \
    --repo-type dataset --revision "$editpack_revision"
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

print_purelib='import sysconfig; print(sysconfig.get_path("purelib"))'
site_packages=""  # of vllm_python, set by capture_machine; for pip the venv's

# The image's variables as the container's first process has them (an SSH shell may not), then
# what vllm says of itself. capture runs it, so a failure goes into the status by hand. That
# environment may hold a token: it never goes into a variable, which bash -x would print.
vllm_image_facts() {
  local name status=0
  if tr '\0' '\n' < /proc/1/environ > /dev/null; then
    for name in VLLM_BUILD_COMMIT VLLM_IMAGE_TAG; do
      tr '\0' '\n' < /proc/1/environ | grep "^$name=" \
        || echo "$name is not set in /proc/1/environ"
    done
  else
    status=1
  fi
  "$vllm_bin_dir/vllm" --version || status=$?
  return "$status"
}

capture_machine() {
  # asked only now: before a first pip install the venv has no Python
  site_packages=$("$vllm_python" -I -c "$print_purelib") \
    || echo "warning: $vllm_python gave no site-packages" >&2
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
  capture nccl_h.txt find "$site_packages" /usr/include /usr/local -name nccl.h
  capture libnccl.txt find "$site_packages" /usr/lib /usr/local -name 'libnccl.so*'
  capture python3_version.txt python3 --version
  capture pip_freeze.txt uv pip freeze --python "$vllm_python"
  capture python_facts.txt "$vllm_python" -I -c "$python_facts"
  capture vllm_image.txt vllm_image_facts
  if [[ "$dcgm" == yes ]]; then capture dcgm_version.txt dcgmi --version; fi
}

nccl_budget_s=600

nccl_log() {
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$nccl_out/run.log"
}

# nccl_step NAME OUTPUT COMMAND...: the command under what is left of the budget, appending to
# OUTPUT; its time and exit status go to run.log. A failure sets $nccl_reason and returns 1.
nccl_step() {
  local name="$1" output="$2" left status=0 began
  shift 2
  left=$(( nccl_budget_s - ($(date +%s) - nccl_started) ))
  if (( left <= 0 )); then
    nccl_reason="the budget of $nccl_budget_s s ran out before $name"
    return 1
  fi
  began=$(date +%s)
  nccl_log "step: $name: $* (budget left $left s)"
  timeout --kill-after=10 "$left" "$@" >> "$output" 2>&1 || status=$?
  nccl_log "step: $name: exit status $status, $(( $(date +%s) - began )) s"
  if (( status != 0 )); then
    nccl_reason="$name failed with exit status $status (124: the budget ran out); see $output"
    return 1
  fi
}

# nccl_find FILE-NAME-PATTERN: the first match under nvidia/nccl in $site_packages.
nccl_find() {
  find "$site_packages" -path "*/nvidia/nccl/*" -name "$1" 2> /dev/null | sort | head -n 1
}

# Link nvcc's CUDA_HOME and the NCCL of $site_packages into $nccl_home, the layout nccl-tests
# builds against.
nccl_prepare() {
  local tool nvcc_path nccl_h nccl_lib
  [[ -x "$harness_python" ]] \
    || { nccl_reason="no $harness_python for the NVLink sampler; run uv sync"; return 1; }
  for tool in nvcc git make; do
    command -v "$tool" > /dev/null || { nccl_reason="$tool is not on PATH"; return 1; }
  done
  nvcc_path=$(readlink -f "$(command -v nvcc)")
  cuda_home=$(dirname "$(dirname "$nvcc_path")")
  nccl_h=$(nccl_find nccl.h)
  nccl_lib=$(nccl_find 'libnccl.so.2')
  if [[ -z "$nccl_h" || -z "$nccl_lib" ]]; then
    nccl_reason="no nccl.h or libnccl.so.2 under nvidia/nccl in $site_packages"
    return 1
  fi
  nccl_log "nvcc: $nvcc_path (CUDA_HOME $cuda_home); nccl.h: $nccl_h; libnccl: $nccl_lib"
  # nccl.h includes its neighbours (nccl_device.h, nccl_device/), so the whole directory is linked
  mkdir -p "$nccl_home/include" "$nccl_home/lib" \
    && ln -sf "$(dirname "$nccl_h")"/* "$nccl_home/include/" \
    && ln -sf "$nccl_lib" "$nccl_home/lib/libnccl.so.2" \
    && ln -sf libnccl.so.2 "$nccl_home/lib/libnccl.so" \
    || { nccl_reason="cannot link NCCL into $nccl_home"; return 1; }
}

nccl_build() {
  nccl_step clone "$nccl_out/run.log" \
    git clone --branch master --depth 1 https://github.com/NVIDIA/nccl-tests.git "$nccl_src" \
    || return 1
  nccl_step source_commit "$nccl_out/source_commit.txt" git -C "$nccl_src" rev-parse HEAD \
    || return 1
  nccl_step build "$nccl_out/build.log" \
    make --directory "$nccl_src" --jobs 8 CUDA_HOME="$cuda_home" NCCL_HOME="$nccl_home"
}

nccl_out_of_budget() {
  (( $(date +%s) >= nccl_started + nccl_budget_s ))
}

# A row of a sampler CSV that is neither the header nor one of the sampler's own (sampler.*).
# One grep: in a pipe, grep -q leaves early and pipefail reports the SIGPIPE of the first grep.
nccl_has_sample() {
  grep -q -v -e '^#' -e '^wall_ts,' -e 'sampler[.]' "$1" 2> /dev/null || return 1  # 2: no file
}

# nccl_counters WHEN NAME: the NVLink counters until the sampler has a first sample and 2 s have
# passed, stopped with SIGTERM (it has no handler before that, and would leave no file); a
# sampler still running when the budget runs out gets SIGKILL. The sampler is harness code, so
# the harness's Python runs it: that one has nvidia-ml-py, vLLM's Python may not.
nccl_counters() {
  local run_dir="$nccl_out/nvlink_$1_$2" status=0 pid began=$SECONDS
  "$harness_python" "$root/bench/sample/sample.py" --source nvlink --run-dir "$run_dir" \
    >> "$nccl_out/run.log" 2>&1 &
  pid=$!
  until { nccl_has_sample "$run_dir/system/nvlink.csv" && (( SECONDS - began >= 2 )); } \
      || ! kill -0 "$pid" 2> /dev/null || nccl_out_of_budget; do
    sleep 0.5
  done
  kill -TERM "$pid" 2> /dev/null || true
  while kill -0 "$pid" 2> /dev/null && ! nccl_out_of_budget; do
    sleep 1
  done
  kill -KILL "$pid" 2> /dev/null || true
  wait "$pid" || status=$?
  nccl_log "nvlink counters $1 $2: exit status $status"
}

# nccl_run NAME [VAR=VALUE...]: counters, all_reduce_perf with the extra environment, counters.
nccl_run() {
  local name="$1" gpus
  shift
  gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  nccl_counters before "$name"
  nccl_step "all_reduce_perf ($name)" "$nccl_out/$name.txt" env \
    LD_LIBRARY_PATH="$nccl_home/lib:${LD_LIBRARY_PATH:-}" NCCL_DEBUG=INFO \
    NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV NCCL_DEBUG_FILE="$nccl_out/$name.nccl.log" "$@" \
    "$nccl_src/build/all_reduce_perf" -b 8 -e 1G -f 2 -g "$gpus" || return 1
  nccl_counters after "$name"
}

# The first free suffix ("", -2, -3, ...): an earlier try on this pod keeps its folders.
nccl_suffix() {
  local suffix="" n=2
  while [[ -e "$volume/nccl-tests-build$suffix" || -e "$setup/nccl_tests$suffix" ]]; do
    suffix="-$n"
    n=$((n + 1))
  done
  echo "$suffix"
}

# The NCCL tests on the idle GPUs; a failure ends them, is written down, and is not fatal.
run_nccl_tests() {
  local suffix work
  suffix=$(nccl_suffix)
  work="$volume/nccl-tests-build$suffix"
  nccl_out="$setup/nccl_tests$suffix"
  nccl_home="$work/nccl-home"
  nccl_src="$work/nccl-tests"
  nccl_started=$(date +%s)
  nccl_reason=""
  mkdir -p "$nccl_out" "$work"
  nccl_log "=== nccl tests start; budget $nccl_budget_s s; work dir $work"
  if nccl_prepare && nccl_build && nccl_run default \
      && nccl_run p2p_disabled NCCL_P2P_DISABLE=1; then
    printf 'done=yes\nreason=both runs ended with exit status 0 in %s s\n' \
      "$(( $(date +%s) - nccl_started ))" > "$nccl_out/result.txt"
  else
    printf 'done=no\nreason=%s\n' "$nccl_reason" > "$nccl_out/result.txt"
  fi
  nccl_log "result: $(tr '\n' ' ' < "$nccl_out/result.txt")"
}

logged install.log install_vllm
if [[ "$dcgm" == yes ]]; then logged dcgm_install.log install_dcgm; fi
if [[ -n "$setup" ]]; then capture_machine; fi
if [[ "$nccl_tests" == yes ]]; then run_nccl_tests; fi
