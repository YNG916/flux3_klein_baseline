#!/usr/bin/env bash
# Run as the main process of a CPU-only Slurm step on the allocated GPU node.
# Keep the enclosing step alive while its detached experiment tmux is active.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
job="${1:?Existing allocation ID required}"
experiment="${2:?Experiment name required}"
wait_for="${3:-}"
socket="cw-$job"
target="=$experiment"
if [[ -n "$wait_for" ]]; then
    for ((i=0; i<120; i++)); do
        if [[ -s "$wait_for" ]]; then break; fi
        sleep 5
    done
    [[ -s "$wait_for" ]] || { echo "Checkpoint handoff receipt missing: $wait_for" >&2; exit 1; }
fi
./mvwd cw run start "$job" "$experiment"
for ((i=0; i<20; i++)); do
    if env -u TMUX tmux -L "$socket" has-session -t "$target" 2>/dev/null; then break; fi
    sleep 1
done
env -u TMUX tmux -L "$socket" has-session -t "$target"
while env -u TMUX tmux -L "$socket" has-session -t "$target" 2>/dev/null; do sleep 15; done
./mvwd cw run status "$experiment"
