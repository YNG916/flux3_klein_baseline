#!/usr/bin/env bash
# Explicitly use a user-supplied allocation. This file never invokes sbatch/salloc.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace_root="${MULTIVIEW_STORAGE_ROOT:-$(cd "$repo_root/../.." && pwd -P)}"
job_id="${1:?Existing allocation ID required}"; shift
[[ "$job_id" =~ ^[0-9]+$ ]] || exit 2
export MULTIVIEW_STORAGE_ROOT="$workspace_root"
export HF_HOME="$workspace_root/cache/huggingface"
export TORCH_HOME="$workspace_root/cache/torch"
export XDG_CACHE_HOME="$workspace_root/cache"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="${CW_CUDA_HOME:-/software/easybuild/x86_64/software/CUDA/13.0.2}"
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -f "$CUDA_HOME/targets/x86_64-linux/include/cuda_runtime.h" ]]; then
  export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
  export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export TORCH_EXTENSIONS_DIR="$workspace_root/cache/torch_extensions/cw-diffusion"
export CUDA_CACHE_PATH="$workspace_root/cache/cuda/cw-diffusion"
export CW_PYTHON="$workspace_root/envs/cw-diffusion/bin/python"
export PATH="$(dirname -- "$CW_PYTHON"):$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MAX_JOBS="${MAX_JOBS:-8}"
command="${1:?Expected validate-gpu, prepare, train, train-full, infer, or eval}"
case "$command" in
  train-full)
    shift
    experiment="${1:?Frozen experiment name required}"
    acceptance="$(realpath -e -- "${2:?Matching four-GPU validation.json required}")"
    milestone=()
    if [[ -n "${3:-}" ]]; then milestone=(--stop-at "$3"); fi
    [[ "$experiment" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
    run_root="$repo_root/artifacts/cw_v2/experiments/$experiment"
    [[ -d "$run_root/reports" ]] || { echo "Run ./mvwd cw init first" >&2; exit 2; }
    end_time="$(squeue -h -j "$job_id" -t RUNNING -o '%e')"
    [[ -n "$end_time" ]] || { echo "Allocation $job_id is not running" >&2; exit 2; }
    lead="${CW_STOP_LEAD_SECONDS:-900}"
    [[ "$lead" =~ ^[1-9][0-9]*$ ]] || exit 2
    stop_at="$(( $(date -d "$end_time" +%s) - lead ))"
    [[ "$stop_at" -gt "$(date +%s)" ]] || { echo "Allocation is already within its stop window" >&2; exit 2; }

    exec 9> "$run_root/.batch-training.lock"
    flock -n 9 || { echo "Another full training attempt owns this experiment" >&2; exit 2; }
    attempt="joint_interactive_${job_id}_$(date -u +%Y%m%dT%H%M%S%N)"
    control="$run_root/reports/$attempt"
    mkdir -- "$control"
    stop_file="$control/STOP_REQUESTED"
    request_stop() { touch -- "$stop_file"; }
    trap request_stop USR1 TERM INT
    export PYTHONPATH="$repo_root/vendor/flux3/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1
    "$CW_PYTHON" -m tools.cw_batch_runtime plan "$experiment" "$attempt" \
      --allow-fresh --allocation "$job_id" --acceptance "$acceptance" --output "$control/plan.json" "${milestone[@]}"

    printf 'Stop request path %s\n' "$stop_file"
    # Poll the immutable end timestamp so the background timer exits within a minute of cleanup.
    (
      while [[ "$(date +%s)" -lt "$stop_at" ]]; do sleep 30; done
      request_stop
    ) &
    timer=$!
    trap 'kill "$timer" 2>/dev/null || true' EXIT
    srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 --cpu-bind=none --cpus-per-task=64 --gres=gpu:4 \
      --immediate=15 --kill-on-bad-exit=1 --chdir="$repo_root" \
      "$CW_PYTHON" -m accelerate.commands.launch --num_processes 4 --multi_gpu --mixed_precision bf16 \
      --module tools.cw_batch_runtime run --plan "$control/plan.json" --stop-file "$stop_file" &
    child=$!
    while true; do
      set +e
      wait "$child"
      status=$?
      set -e
      if kill -0 "$child" 2>/dev/null; then continue; fi
      break
    done
    [[ "$status" -eq 0 ]] || exit "$status"
    [[ -f "$control/completion.json" ]] || { echo "Missing verified completion receipt" >&2; exit 3; }
    ;;
  validate-gpu|eval)
    exec srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 --cpu-bind=none --cpus-per-task=16 --gres=gpu:1 --immediate=15 --kill-on-bad-exit=1 --chdir="$repo_root" ./mvwd cw "$@" ;;
  validate-gpu-ddp)
    shift
    export PYTHONPATH="$repo_root/vendor/flux3/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
    exec srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 --cpu-bind=none --cpus-per-task=64 --gres=gpu:4 --immediate=15 --kill-on-bad-exit=1 --chdir="$repo_root" \
      "$CW_PYTHON" -m accelerate.commands.launch --num_processes 4 --multi_gpu --mixed_precision bf16 --module cw_diffusion.cli validate-gpu --ddp "$@" ;;
  prepare|train|infer)
    export PYTHONPATH="$repo_root/vendor/flux3/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
    exec srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 --cpu-bind=none --cpus-per-task=64 --gres=gpu:4 --immediate=15 --kill-on-bad-exit=1 --chdir="$repo_root" \
      "$CW_PYTHON" -m accelerate.commands.launch --num_processes 4 --multi_gpu --mixed_precision bf16 --module cw_diffusion.cli "$@" ;;
  *) echo "Unsupported GPU command: $command" >&2; exit 2 ;;
esac
