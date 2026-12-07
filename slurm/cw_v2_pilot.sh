#!/usr/bin/env bash
# Bounded real training followed by full Euler preview on an existing authorized allocation.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
job="${1:?existing allocation ID required}"
exp="${2:?fresh experiment name required}"
acceptance="${3:?four-GPU acceptance directory required}"
selection="${4:?pinned validation selection required}"
stop_at="${5:-8}"
[[ "$job" =~ ^[0-9]+$ && "$stop_at" =~ ^[1-9][0-9]*$ ]]
config=configs/cw/full.json
workspace="${MULTIVIEW_STORAGE_ROOT:-$(cd "$repo/../.." && pwd -P)}"
export PYTHONPATH="$repo/vendor/flux3/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
"$workspace/envs/cw-diffusion/bin/python" - "$acceptance/validation.json" "$config" <<'PY'
from pathlib import Path
import sys
from cw_diffusion.checkpoint import source_identity, environment_identity
from flux_mvwd.common import read_json, file_hash
p, config = map(Path, sys.argv[1:])
a = read_json(p)
if not (a['complete'] and a['world_size'] == 4 and a['sources'] == source_identity()
        and a['environment'] == environment_identity() and a['config_sha256'] == file_hash(config)
        and a['renderer_oracle']['sparse_render_alpha_and_feature_parity']
        and a['renderer_oracle']['sparse_write_observation_gradient']
        and a['zero_adapter_max_velocity_error'] == 0):
    raise SystemExit('Matching complete four-GPU acceptance is required')
PY
./mvwd cw init "$exp" --config "$config"
run="$repo/artifacts/cw_v2/experiments/$exp"
attempt="pilot_${job}_s${stop_at}"
preview="${attempt}_val42"
./slurm/cw_existing_allocation.sh "$job" train "$exp" "$attempt" --stop-at "$stop_at"
checkpoint="$run/training/$attempt/interrupted"
"$workspace/envs/cw-diffusion/bin/python" - "$checkpoint" "$stop_at" <<'PY'
from pathlib import Path
import sys
from tools.cw_batch_runtime import verify_checkpoint
from flux_mvwd.common import read_json
p = Path(sys.argv[1])
m = read_json(p/'metadata.json')
verify_checkpoint(p,m['contract'])
if m['progress']['step'] != int(sys.argv[2]) or m['contract']['target_updates'] <= m['progress']['step']:
    raise SystemExit('Expected resumable bounded pilot checkpoint in the full training contract')
PY
./slurm/cw_existing_allocation.sh "$job" infer "$exp" "$preview" --checkpoint "$checkpoint" \
    --selection "$selection" --split val --seed 42
./slurm/cw_existing_allocation.sh "$job" eval "$exp" "${preview}_metrics" \
    --predictions "$run/predictions/$preview" --preview
./mvwd cw review "$exp" "${preview}_review" --predictions "$run/predictions/$preview"
