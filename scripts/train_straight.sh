#!/usr/bin/env bash
# Run from an activated Isaac Lab environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/source/bilnd_depth_lab${PYTHONPATH:+:$PYTHONPATH}"
export UNITREE_ROS_DIR="${UNITREE_ROS_DIR:-$PWD/../unitree_ros}"
torch_lib=$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$torch_lib${CONDA_PREFIX:+:$CONDA_PREFIX/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
seed=${SEED:-42}
case "${1:-}" in
    smoke) stages=(1 1 1 1); ppo=32; depth=8; student=2; mix=1; steps=50 ;;
    train) stages=(1500 1000 1000 1500); ppo=${PPO_ENVS:-4096}; depth=${DEPTH_ENVS:-128}; student=3000; mix=500; steps=999 ;;
    *) echo 'Usage: bash scripts/train_straight.sh smoke|train' >&2; exit 2 ;;
esac
mkdir -p logs/straight
run=$(mktemp -d "$PWD/logs/straight/$1-${seed}-XXXXXXXX")
echo "Checkpoint paths and metrics: $run"
base=scripts/rsl_rl
for role in Blind Teacher; do
    python "$base/train_staged.py" --straight_training --task "G1-$role-Velocity-v0" \
        --num_envs "$ppo" --seed "$seed" --iterations "${stages[@]}" --checkpoint_out "$run/$role.txt"
done
python "$base/train.py" --task G1-Depth-Student-Velocity-v0 --straight_training \
    --teacher_checkpoint "$(cat "$run/Teacher.txt")" --checkpoint_out "$run/Student.txt" \
    --num_envs "$depth" --seed "$seed" --headless --max_iterations "$student" --mix_steps "$mix"
for role in Blind Teacher Student; do
    task="G1-$role-Velocity-v0"
    if [[ "$role" == Student ]]; then task=G1-Depth-Student-Velocity-v0; fi
    python "$base/play.py" --task "$task" --checkpoint "$(cat "$run/$role.txt")" \
        --headless --terrain flat --vx 0.5 --steps "$steps" --num_envs 1 --seed "$seed" | tee "$run/$role.log"
    grep '^Drift ' "$run/$role.log" | sed "s/^/$role /" >> "$run/drift.txt"
done
cat "$run/drift.txt"
echo "Results: $run"
