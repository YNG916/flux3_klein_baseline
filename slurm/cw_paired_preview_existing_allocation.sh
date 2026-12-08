#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
job="${1:?Usage: bash slurm/cw_paired_preview_existing_allocation.sh JOB_ID CHECKPOINT NAME [--no-feedback]}"
checkpoint="${2:?Complete CW checkpoint directory required}"
name="${3:?Unique preview name required}"
[[ "$job" =~ ^[0-9]+$ && "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]
shift 3
infer_options=()
if [[ "${1:-}" == --no-feedback ]]; then
  infer_options+=(--no-feedback)
  shift
fi
[[ "$#" -eq 0 ]]

exp=20261117_cw_full10ep_4h100_v1
base="$repo/artifacts/mvwd/experiments/20261022_l1_full10ep_4h100_v3"
root="$repo/artifacts/cw/experiments/$exp"
workspace="${MULTIVIEW_STORAGE_ROOT:-$(cd "$repo/../.." && pwd -P)}"
python="$workspace/envs/cw-diffusion/bin/python"
preview=("$python" -m tools.cw_paired_preview "$exp" --checkpoint "$checkpoint"
  --reference "$base/predictions/final_val3_seed42_20261026"
  --selection "$base/selections/final_val3_20261026/selection.json")

export MULTIVIEW_STORAGE_ROOT="$workspace"
export PYTHONPATH="$repo/vendor/flux3/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$workspace/cache/huggingface" HF_HUB_OFFLINE=1
export TORCH_HOME="$workspace/cache/torch" XDG_CACHE_HOME="$workspace/cache"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export CUDA_HOME="${CW_CUDA_HOME:-/software/easybuild/x86_64/software/CUDA/13.0.2}"
export PATH="$CUDA_HOME/bin:$(dirname -- "$python"):$PATH"
export TORCH_EXTENSIONS_DIR="$workspace/cache/torch_extensions/cw-diffusion"
export CUDA_CACHE_PATH="$workspace/cache/cuda/cw-diffusion"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
if [[ -f "$CUDA_HOME/targets/x86_64-linux/include/cuda_runtime.h" ]]; then
  export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
  export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

[[ ! -e "$root/predictions/$name" && ! -e "$root/evaluations/${name}_metrics" ]]
[[ ! -e "$root/reports/${name}_paired.json" ]]
srun --jobid="$job" --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
  --cpus-per-task=16 --gres=gpu:1 --immediate=15 --kill-on-bad-exit=1 \
  --chdir="$repo" "${preview[@]}" --name "$name" "${infer_options[@]}"
./slurm/cw_existing_allocation.sh "$job" eval "$exp" "${name}_metrics" \
  --predictions "$root/predictions/$name" --preview
./mvwd cw review "$exp" "${name}_review" --predictions "$root/predictions/$name"
"${preview[@]}" --compare "$base/evaluations/final_val3_metrics_20261026/metrics.json" \
  "$root/evaluations/${name}_metrics/metrics.json" | tee "$root/reports/${name}_paired.json"
