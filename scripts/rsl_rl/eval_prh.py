"""Headless paired MuJoCo evaluation. No oracle input to any controller."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from bilnd_depth_lab import course
from bilnd_depth_lab.prh import Faults, MODES, load_pair
from bilnd_depth_lab.sim2sim import Simulation, scene

FAULTS = ("clean", "dropout", "occlusion", "noise", "freeze", "blackout")


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(1)
    ctrl, cfg, identity = load_pair(args.blind, args.student, "cpu", checkpoint=args.prh)
    ctrl.heads.eval()
    model = scene(args.mujoco_dir, args.terrain, args.level, args.seed)
    folder = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(dict(vars(args), actors=identity), default=str, indent=2))
    print("Results:", folder.resolve())
    with (folder / "summary.csv").open("w", newline="") as summary:
        report = csv.writer(summary)
        report.writerow(["mode", "status", "steps", "x_m", "switches", "switch_jump_mean",
                         "jump_mean", "vx_rmse", "bad_frame_recall", "clean_false_alarm",
                         "y_end_m", "yaw_change_deg", "vy_heading_rms", "min_valid_fraction"])
        for mode in args.modes:
            ctrl.reset()
            ctrl.mode = mode
            sim = Simulation(model, cfg["joint_ids_map"], cfg, seed=args.seed)
            faults = Faults(args.seed, "cpu")
            status = "limit"
            r0 = sim.d.body("pelvis").xmat
            previous_yaw = math.atan2(r0[3], r0[0])
            heading_change = 0.
            min_valid = 1.
            lateral_sq = 0.
            jumps, switches, errors, bad, alarms = [], [], [], [], []
            with (folder / f"{mode}.csv").open("w", newline="") as stream:
                log = csv.writer(stream)
                log.writerow(["step", "fault", "label_quality", "score", "branch", "switch", "beta",
                              "action_jump_l2", "x_m", "y_m", "vx_heading", "vx_cmd",
                              "vy_heading", "yaw_deg", "yaw_rate_rad_s", "valid_fraction_pre_fault"])
                for i in range(args.steps):
                    p, clean = sim.observe("student", [args.vx, 0., 0.])
                    active = args.start <= i < args.start + args.duration
                    kind = FAULTS.index(args.fault) if active else 0
                    obs, label = faults.apply(torch.tensor(clean, dtype=torch.float32)[None],
                                              torch.tensor([kind]), torch.tensor([i == 0]))
                    act, out = ctrl.step(torch.tensor(p, dtype=torch.float32)[None], obs)
                    sim.step(act[0].numpy())
                    d = sim.d
                    x, y, z = d.qpos[:3]
                    r = d.body("pelvis").xmat
                    yaw = math.atan2(r[3], r[0])
                    vx = math.cos(yaw)*d.qvel[0] + math.sin(yaw)*d.qvel[1]
                    vy = -math.sin(yaw)*d.qvel[0] + math.cos(yaw)*d.qvel[1]
                    delta = math.remainder(yaw - previous_yaw, 2 * math.pi)
                    heading_change += delta
                    previous_yaw = yaw
                    lateral_sq += vy**2
                    valid = float(sim.rays.image.valid.mean())
                    min_valid = min(min_valid, valid)
                    errors.append((vx - args.vx)**2)
                    jump = out["jump"].item()
                    if i:
                        jumps.append(jump)
                    if out["switched"].item():
                        switches.append(jump)
                    q, score = label.mean().item(), out["score"].item()
                    if q < .6:
                        bad.append(score < .6)
                    elif kind == 0:
                        alarms.append(score < .6)
                    log.writerow([i, FAULTS[kind], q, score, "student" if out["visual"].item() else "blind",
                                  int(out["switched"].item()), out["beta"].item(), jump, x, y, vx, args.vx,
                                  vy, math.degrees(yaw), delta / cfg["step_dt"], valid])
                    result = course.result(x, y, z) if args.terrain == "course" else None
                    if z < .2 or r[8] < math.cos(.8):
                        status = "fall"
                        break
                    if result:
                        status = result
                        break
            def mean(seq):
                return float(np.mean(seq)) if seq else ""
            report.writerow([mode, status, i+1, x, len(switches), mean(switches), mean(jumps),
                             math.sqrt(mean(errors)), mean(bad), mean(alarms), y, math.degrees(heading_change),
                             math.sqrt(lateral_sq/(i+1)), min_valid])
            summary.flush()
            print(f"{mode:12} {status:12} x={x:.2f} m   switches={len(switches)} "
                  f"y={y:+.2f} m  yaw_change={math.degrees(heading_change):+.1f} deg  "
                  f"min_depth_valid={min_valid:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blind", "student", "prh"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--fault", choices=FAULTS, default="blackout")
    p.add_argument("--start", type=int, default=100)
    p.add_argument("--duration", type=int, default=75)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--terrain", choices=("flat", "course"), default="course")
    p.add_argument("--level", type=int, choices=range(9), default=5)
    p.add_argument("--vx", type=float, default=.5)
    p.add_argument("--mujoco_dir", default=os.getenv("UNITREE_MUJOCO_DIR", "../unitree_mujoco"))
    p.add_argument("--output", type=Path, default=Path("logs/prh_eval"))
    args = p.parse_args()
    if min(args.seed, args.start, args.duration) < 0 or args.steps < 1 or not math.isfinite(args.vx):
        p.error("Invalid timing, seed or speed")
    evaluate(args)
