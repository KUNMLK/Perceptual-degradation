#!/usr/bin/env bash
# Select the actors recorded by one completed straight-training run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/source/bilnd_depth_lab${PYTHONPATH:+:$PYTHONPATH}"
export UNITREE_ROS_DIR="${UNITREE_ROS_DIR:-$PWD/../unitree_ros}"
export UNITREE_MUJOCO_DIR="${UNITREE_MUJOCO_DIR:-$PWD/../unitree_mujoco}"
if [[ -z "${RUN:-}" ]]; then
    RUN=$(python - <<'PY'
from pathlib import Path
runs = [p for p in Path('logs/straight').glob('train-*/Student.txt') if (p.parent/'Blind.txt').is_file()]
if not runs:
    raise SystemExit('Set RUN to the directory containing Blind.txt and Student.txt')
print(max(runs, key=lambda p: p.stat().st_mtime_ns).parent)
PY
)
fi
blind=$(cat "$RUN/Blind.txt")
student=$(cat "$RUN/Student.txt")
[[ -f "$blind" && -f "$student" ]] || { echo "Missing actors in $RUN" >&2; exit 1; }
seed=${SEED:-42}
pair=(--blind "$blind" --student "$student" --seed "$seed")
echo "Actors: $blind | $student"
case "${1:-}" in
    smoke|train)
        torch_lib=$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "lib")')
        export LD_LIBRARY_PATH="$torch_lib${CONDA_PREFIX:+:$CONDA_PREFIX/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        if [[ "$1" == smoke ]]; then n=8; it=2; else n=${NUM_ENVS:-64}; it=${ITERS:-500}; fi
        pointer="$RUN/prh_v2_$1.txt"
        python scripts/rsl_rl/train_prh.py --task G1-Depth-Student-Velocity-v0 --headless \
            "${pair[@]}" --prh_version v2 --action_scale "${ACTION_SCALE:-10}" \
            --num_envs "$n" --max_iterations "$it" --checkpoint_out "$pointer"
        echo "Checkpoint path recorded in $pointer"
        ;;
    eval)
        checkpoint=${PRH_V2:-$(cat "$RUN/prh_v2_train.txt")}
        for fault in clean dropout occlusion noise freeze blackout; do
            extra=()
            case "$fault" in
                dropout) extra=(--dropout "${DROPOUT:-0.05}");;
                noise) extra=(--noise_m "${NOISE_M:-0.2}");;
            esac
            echo "Evaluating $fault | $checkpoint"
            python scripts/rsl_rl/eval_prh.py "${pair[@]}" --prh "$checkpoint" --profile varied \
                --terrain course --level "${LEVEL:-5}" --vx 0.5 --steps "${STEPS:-2200}" \
                --fault "$fault" --start "${START:-100}" --duration "${DURATION:-75}" "${extra[@]}" \
                --modes blind student hard hysteresis pixel no_token prh --output logs/prh_v2_eval
        done
        ;;
    *) echo 'Usage: bash scripts/prh_v2.sh smoke|train|eval' >&2; exit 2 ;;
esac
