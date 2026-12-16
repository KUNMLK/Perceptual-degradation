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
from bilnd_depth_lab.prh_v2 import Bursts, MODES_V2, action_quality
from bilnd_depth_lab.prh_v3 import MODES_V3
from bilnd_depth_lab.sim2sim import Simulation, scene

FAULTS = ("clean", "dropout", "occlusion", "noise", "freeze", "blackout")


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(1)
    ctrl, cfg, identity = load_pair(args.blind, args.student, "cpu", checkpoint=args.prh)
    ctrl.heads.eval()
    v3 = ctrl.version == "v3"
    v2 = ctrl.version in ("v2", "v3")
    if not v3 and set(args.modes) - set(MODES_V2):
        raise ValueError("v3 ablations require a v3 checkpoint")
    if v3:
        args.disabled = ctrl.disabled
        args.risk_horizon = ctrl.horizon
    if not v2 and "pixel" in args.modes:
        raise ValueError("pixel ablation requires a v2 or v3 checkpoint")
    custom = any(value is not None for value in (args.dropout, args.noise_m, args.occlusion))
    if args.profile == "legacy" and custom:
        raise ValueError("Use --profile varied to override fault strengths")
    varied = args.profile == "varied" or (args.profile == "auto" and (v2 or custom))
    args.profile = "varied" if varied else "legacy"
    args.version = ctrl.version
    args.action_scale = getattr(ctrl, "scale", None)
    if varied:
        args.dropout = .75 if args.dropout is None else args.dropout
        args.noise_m = .36 if args.noise_m is None else args.noise_m
        args.occlusion = .75 if args.occlusion is None else args.occlusion
        params = torch.tensor([[args.dropout, args.noise_m, args.occlusion, .5]])
    print(f"PRH {ctrl.version} | fault profile: {args.profile}")
    model = scene(args.mujoco_dir, args.terrain, args.level, args.seed)
    folder = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(dict(vars(args), actors=identity), default=str, indent=2))
    print("Results:", folder.resolve())
    with (folder / "summary.csv").open("w", newline="") as summary:
        report = csv.writer(summary)
        report.writerow(["mode", "status", "steps", "x_m", "switches", "switch_jump_mean",
                         "jump_mean", "vx_rmse", "bad_frame_recall", "clean_false_alarm",
                         "y_end_m", "yaw_change_deg", "vy_heading_rms", "min_valid_fraction", "action_mae", "pixel_mae",
                         "to_blind_jump", "to_student_jump", "first_blind_step", "first_recovery_step"])
        for mode in args.modes:
            enter, recover = [], []
            ctrl.reset()
            ctrl.mode = mode
            sim = Simulation(model, cfg["joint_ids_map"], cfg, seed=args.seed)
            faults = (Bursts if varied else Faults)(args.seed, "cpu")
            status = "limit"
            r0 = sim.d.body("pelvis").xmat
            previous_yaw = math.atan2(r0[3], r0[0])
            heading_change = 0.
            min_valid = 1.
            lateral_sq = 0.
            jumps, switches, errors, bad, alarms = [], [], [], [], []
            action_errors, pixel_errors = [], []
            with (folder / f"{mode}.csv").open("w", newline="") as stream:
                log = csv.writer(stream)
                log.writerow(["step", "fault", "label_quality", "score", "branch", "switch", "beta",
                              "action_jump_l2", "x_m", "y_m", "vx_heading", "vx_cmd",
                              "vy_heading", "yaw_deg", "yaw_rate_rad_s", "valid_fraction_pre_fault",
                              "pixel_score", "action_score", "action_target", "future_score",
                              "repeat_frames", "token_age"])
                for i in range(args.steps):
                    p, clean = sim.observe("student", [args.vx, 0., 0.])
                    active = args.start <= i < args.start + args.duration
                    kind = FAULTS.index(args.fault) if active else 0
                    options = dict(params=params, valid=torch.as_tensor(sim.rays.image.valid)) if varied else {}
                    clean_tensor = torch.tensor(clean, dtype=torch.float32)[None]
                    prop = torch.tensor(p, dtype=torch.float32)[None]
                    obs, label = faults.apply(clean_tensor, torch.tensor([kind]), torch.tensor([i == 0]), **options)
                    act, out = ctrl.step(prop, obs)
                    # Diagnostics only, after the controller commits its action.
                    pixel_score = out.get("pixel", out["score"]).item()
                    action_score = target = ""
                    if v2:
                        target = action_quality(ctrl.student(prop, clean_tensor), out["student"], ctrl.scale).item()
                        action_score = out["predicted"].item()
                        action_errors.append(abs(target - action_score))
                    pixel_errors.append(abs(label.mean().item() - pixel_score))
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
                        (recover if out["visual"].item() else enter).append((i, jump))
                    q, score = label.mean().item(), out["score"].item()
                    diagnostic_target = target if v2 and mode != "pixel" else q
                    # Future quality and instantaneous action quality have different labels.
                    if v3 and mode != "pixel":
                        if kind == 0 and not (args.start + args.duration <= i < args.start + args.duration + 2):
                            alarms.append(score < .6)
                    elif diagnostic_target < .6:
                        bad.append(score < .6)
                    elif kind == 0 and not (v2 and args.start + args.duration <= i < args.start + args.duration + 2):
                        alarms.append(score < .6)
                    log.writerow([i, FAULTS[kind], q, score, "student" if out["visual"].item() else "blind",
                                  int(out["switched"].item()), out["beta"].item(), jump, x, y, vx, args.vx,
                                  vy, math.degrees(yaw), delta / cfg["step_dt"], valid, pixel_score, action_score, target,
                                  out["future"].item() if v3 and "no_future" not in ctrl.disabled else "",
                                  out["repeated"].item() if v3 else "", out["age"].item() if v3 else ""])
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
                             math.sqrt(lateral_sq/(i+1)), min_valid, mean(action_errors), mean(pixel_errors),
                             mean([j for _, j in enter]), mean([j for _, j in recover]),
                             enter[0][0] if enter else "", recover[0][0] if recover else ""])
            summary.flush()
            print(f"{mode:12} {status:12} x={x:.2f} m   switches={len(switches)} "
                  f"y={y:+.2f} m  yaw_change={math.degrees(heading_change):+.1f} deg  "
                  f"min_depth_valid={min_valid:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blind", "student", "prh"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=MODES_V3, default=MODES)
    p.add_argument("--fault", choices=FAULTS, default="blackout")
    p.add_argument("--profile", choices=("auto", "varied", "legacy"), default="auto")
    p.add_argument("--dropout", type=float, help="Probability of dropping valid rays")
    p.add_argument("--noise_m", type=float, help="Gaussian sigma in metres")
    p.add_argument("--occlusion", type=float, help="Fraction of columns masked in centre")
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
    for name, fault in (("dropout", "dropout"), ("noise_m", "noise"), ("occlusion", "occlusion")):
        value = getattr(args, name)
        if value is not None and (args.fault != fault or not math.isfinite(value)
                                  or value < 0 or (name != "noise_m" and value > 1)):
            p.error(f"Check --{name} and --fault {fault}")
    evaluate(args)
