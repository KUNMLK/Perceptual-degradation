"""Paired counterfactual rollouts from one clean Student trajectory (G1 MuJoCo).
Run from the repository root with --batch logs/prh_v3_eval/<batch>.
"""
import argparse
import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch

sys.path.insert(0, str(Path("source/bilnd_depth_lab").resolve()))
from bilnd_depth_lab import course
from bilnd_depth_lab.deployment import DT, digest
from bilnd_depth_lab.prh import STEPS, load_pair
from bilnd_depth_lab.prh_v2 import Bursts
from bilnd_depth_lab.sim2sim import Simulation, scene

FAULTS = ("clean", "dropout", "occlusion", "noise", "freeze", "blackout")
FAILURES = ("fall", "off course", "below track")


def fork(sim):
    # Only immutable model/PD parameters are shared. MuJoCo data copy includes solver warm start.
    branch = copy.copy(sim)
    branch.d = copy.copy(sim.d)
    branch.last = sim.last.copy()
    branch.states = copy.deepcopy(sim.states)
    branch.frames = copy.deepcopy(sim.frames)
    branch.rays = copy.copy(sim.rays)
    branch.rays.data = branch.d
    branch.rays.rng = copy.deepcopy(sim.rays.rng)
    branch.rays.image = branch.rays.grid = None
    return branch


def snapshot_ctrl(ctrl):
    branch = copy.copy(ctrl)
    for name in ctrl.buffers:
        setattr(branch, name, getattr(ctrl, name).clone())
    return branch


def status(sim):
    x, y, z = sim.d.qpos[:3]
    if z < .2 or sim.d.body("pelvis").xmat[8] < math.cos(.8):
        return "fall"
    return course.result(x, y, z) or "running"


def observe(sim, cmd):
    return tuple(torch.as_tensor(v, dtype=torch.float32)[None] for v in sim.observe("student", cmd))


def inject(source, sim, depth, fault, params, reset=False):
    return source.apply(depth, torch.tensor([FAULTS.index(fault)]), torch.tensor([reset]),
                        params=params, valid=torch.as_tensor(sim.rays.image.valid))[0]


def metrics(sim, vx):
    r = sim.d.body("pelvis").xmat
    yaw = math.atan2(r[3], r[0])
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = sim.d.qvel[:2]
    speed = (c*dx + s*dy - vx)**2 + (-s*dx + c*dy)**2
    # Free joint angular velocity is local. Project onto world vertical.
    turn = float(r[6:9] @ sim.d.qvel[3:6])**2
    tilt = r[6]**2 + r[7]**2
    return speed, turn, tilt


def score(trace, horizon):
    """Bound tracking costs to [0, 1]. Include failure explicitly and charge missing steps."""
    sub = trace[:horizon]
    end = sub[-1]
    failed = end["status"] in FAILURES
    total = sum(min(1., 2*t["speed_sq"] + .5*t["turn_sq"] + 4*t["tilt_sq"]) for t in sub)
    if failed:
        total += horizon - len(sub)
    return dict(J=total/horizon + float(failed), status=end["status"], observed=len(sub),
                x_end=end["x"], y_end=end["y"], peak_tilt_deg=max(t["tilt_deg"] for t in sub),
                jump_in=sub[0]["jump"], peak_jump=max(t["jump"] for t in sub))


def forced(ctrl, prop, depth, previous, token, j, duration, window):
    # Oracle timing for a controlled adapter ablation only. Never used for the primary costs.
    visual = j >= duration
    if isinstance(window, tuple):
        window = window[1] if visual else window[0]
    elapsed = j-duration if visual else j
    beta = max(0., 1.-elapsed/window) if window else 0.
    base = ctrl.student(prop, depth) if visual else ctrl.blind(prop)
    if beta:
        direction = 1. if visual else -1.
        inputs = torch.cat((ctrl.student.norm(prop), token, base, previous,
                            prop.new_tensor([[beta, direction]])), 1)
        base = base + beta * ctrl.heads.adapter(inputs)
    return base, beta, visual


def rollout(sim0, ctrl0, burst0, cmd, params, fault, duration, steps, mode, window=0):
    sim = fork(sim0)
    ctrl = snapshot_ctrl(ctrl0)
    ctrl.mode = "prh"
    burst = copy.deepcopy(burst0)
    previous = torch.as_tensor(sim.last, dtype=torch.float32)[None]
    memory = ctrl.heads.summarize(ctrl.cache, ctrl.keep, not ctrl.off("no_spatial"))
    trace = []
    for j in range(steps):
        p, clean = observe(sim, cmd)
        kind = fault if j < duration and mode != "clean" else "clean"
        depth = inject(burst, sim, clean, kind, params)
        beta, q, used = 0., "", False
        if mode in ("clean", "damaged"):
            action, visual = ctrl.student(p, depth), True
        elif mode == "blind":
            action, visual = ctrl.blind(p), False
        elif mode == "prh":
            action, info = ctrl.step(p, depth)
            visual = info["visual"].item()
            q, beta = info["score"].item(), info["beta"].item()
        else:
            available = mode == "token" and ctrl.age.item()+j+1 <= STEPS
            token = memory if available else torch.zeros_like(memory)
            action, beta, visual = forced(ctrl, p, depth, previous, token, j, duration, window)
            used = bool(available and beta and memory.abs().sum().item())
        jump = (action-previous).norm().item()
        previous = action
        sim.step(action[0].numpy())
        speed, turn, tilt = metrics(sim, cmd[0])
        x, y = sim.d.qpos[:2]
        trace.append(dict(j=j, kind=kind, branch="student" if visual else "blind", score=q,
                          beta=beta, token_used=int(used) if mode in ("token", "zero") else "",
                          jump=jump, x=x, y=y, speed_sq=speed, turn_sq=turn, tilt_sq=tilt,
                          tilt_deg=math.degrees(math.acos(np.clip(sim.d.body("pelvis").xmat[8], -1, 1))),
                          status=status(sim)))
        if trace[-1]["status"] != "running":
            break
    return trace


def save(path, data):
    if data:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def handover_pairs(rows):
    keys = ("site", "fault", "horizon", "window")
    index = {(tuple(r[k] for k in keys), r["mode"]): r for r in rows}
    pairs = []
    for (key, mode), row in index.items():
        if mode != "token":
            continue
        zero = index[key, "zero"]
        hard = index.get((key[:-1] + (0,), "hard"))
        pairs.append(dict(zip(keys, key), token_steps=row["token_steps"],
                          J_token=row["J"], J_zero=zero["J"], J_hard=hard["J"] if hard else "",
                          token_gain=zero["J"]-row["J"] if row["token_steps"] else "",
                          jump_token=row["jump_in"], jump_zero=zero["jump_in"],
                          restore_token=row["jump_at_restore"], restore_zero=zero["jump_at_restore"]))
    return pairs


def paired(site, sim, ctrl, burst, cmd, params, args, output):
    max_h = max(args.horizons)
    comparison, summary, series = [], [], []
    common = dict(site=site, start_step=round(sim.d.time/DT), x0=sim.d.qpos[0], y0=sim.d.qpos[1])
    base = {}
    for mode in ("clean", "blind"):
        base[mode] = rollout(sim, ctrl, burst, cmd, params, "clean", 0, max_h, mode)
    for fault in args.faults:
        case = dict(**common, fault=fault)
        traces = {(m, 0): t for m, t in base.items()}
        for mode in ("damaged", "prh"):
            traces[mode, 0] = rollout(sim, ctrl, burst, cmd, params, fault, args.duration, max_h, mode)
        for w in args.handover:
            for mode in (("token", "zero") if w else ("hard",)):
                traces[mode, w] = rollout(sim, ctrl, burst, cmd, params, fault, args.duration, max_h, mode, w)
        if fault == "clean" and traces["damaged", 0] != base["clean"]:
            raise RuntimeError("Clean controls diverged. Reject this batch.")
        for (mode, w), trace in traces.items():
            series.extend(dict(**case, mode=mode, window=w, **row) for row in trace)
        for h in args.horizons:
            scores = {}
            for (mode, w), trace in traces.items():
                result = score(trace, h)
                scores[mode, w] = result["J"]
                recovery = trace[args.duration]["jump"] if args.duration < min(h, len(trace)) else ""
                summary.append(dict(**case, horizon=h, mode=mode, window=w, **result,
                                    jump_at_restore=recovery,
                                    token_steps=sum(t["token_used"] for t in trace[:h]) if mode in ("token","zero") else ""))
            c, d, b, a = (scores[m, 0] for m in ("clean", "damaged", "blind", "prh"))
            routed = traces["prh", 0][:h]
            switch = next((r["j"] for r in routed if r["branch"] == "blind"), None)
            comparison.append(dict(**case, horizon=h, clean=c, damaged=d, blind=b, prh=a,
                                   delta_vision=d-c, blind_gain=d-b, prh_gain=d-a,
                                   q0=routed[0]["score"], qmin=min(t["score"] for t in routed),
                                   first_blind_j=switch))
            print(f"{site:10} {fault:10} {h:4} {c:7.3f} {d:7.3f} {b:7.3f} {a:7.3f}"
                  f" {d-c:+8.3f} {d-b:+8.3f} {d-a:+8.3f} {str(switch):>6}", flush=True)
    save(output/f"{site}_trace.csv", series)
    return comparison, summary


@torch.inference_mode()
def run(args, evaluator=None):
    torch.set_num_threads(1)
    files = [p for p in args.batch.glob("*/run.json") if json.loads(p.read_text())["fault"] == "clean"]
    if len(files) != 1:
        raise ValueError("Expected one clean reference run in --batch")
    cfg = json.loads(files[0].read_text())
    if cfg["version"] != "v3" or cfg["terrain"] != "course":
        raise ValueError("Select a PRH v3 course batch")
    ck = Path(cfg["prh"])
    ctrl, config, hashes = load_pair(Path(cfg["blind"]), Path(cfg["student"]), "cpu", checkpoint=ck)
    if hashes != cfg["actors"] or ctrl.version != "v3" or ctrl.disabled:
        raise ValueError("Use matching actors and the full v3 checkpoint")
    ctrl.heads.eval()
    ctrl.mode = "student"
    seed = cfg["seed"] if args.seed is None else args.seed
    model = scene(cfg["mujoco_dir"], "course", cfg["level"], seed)
    sim = Simulation(model, config["joint_ids_map"], config, seed=seed)
    cmd = [cfg["vx"], 0., 0.]
    params = torch.tensor([[args.dropout, args.noise_m, args.occlusion, .5]])
    burst = Bursts(seed, "cpu")
    output = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    meta = dict(args=vars(args), source=cfg, checkpoint_sha256=digest(ck), seed=seed, dt=DT,
                mujoco=mj.__version__, cost="mean capped tracking error + failure")
    (output/"run.json").write_text(json.dumps(meta, default=str, indent=2))
    print("Results:", output.resolve(), flush=True)
    if evaluator is None:
        print("Site       Fault         H   Clean Damaged   Blind     PRH  dVision   B-Gain   P-Gain  Bstep")
    comparisons, summaries = [], []
    pending = list(args.sites)
    for step in range(cfg["steps"]):
        for site in pending.copy():
            if site == "early":
                reached = step >= cfg["start"]
            else:
                reached = sim.d.qpos[0] >= (course.GAPS if site == "gaps" else course.STONES)-args.lead
            if reached:
                if step < 1:
                    raise ValueError("Need a non-empty clean prefix for freeze and history")
                a, b = (evaluator or paired)(site, sim, ctrl, burst, cmd, params, args, output)
                comparisons.extend(a)
                summaries.extend(b)
                save(output/"comparison.csv", comparisons)
                save(output/"branches.csv", summaries)
                pairs = handover_pairs(summaries) if evaluator is None else []
                save(output/"handover.csv", pairs)
                if pairs and not any(r["token_steps"] for r in pairs if r["site"] == site):
                    print(f"{site}: no active token. Token gain left blank.")
                pending.remove(site)
        if not pending:
            break
        p, depth = observe(sim, cmd)
        obs = inject(burst, sim, depth, "clean", params, step == 0)
        action, _ = ctrl.step(p, obs)
        sim.step(action[0].numpy())
        if status(sim) != "running":
            break
    if pending:
        print("Skipped unreachable clean-prefix sites:", pending, flush=True)
        (output/"skipped.json").write_text(json.dumps(pending))
    print("Results:", output.resolve(), flush=True)
    if not comparisons:
        raise RuntimeError("No requested sites reached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("logs/counterfactual"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sites", nargs="+", choices=("early", "gaps", "stones"), default=["early","gaps","stones"])
    parser.add_argument("--faults", nargs="+", choices=FAULTS, default=list(FAULTS))
    parser.add_argument("--duration", type=int, default=75, help="Duration of injected fault in steps")
    parser.add_argument("--horizons", nargs="+", type=int, default=[25,75,150])
    parser.add_argument("--handover", nargs="+", type=int, default=[], help="Additional forced adapter windows, 0 = hard")
    parser.add_argument("--lead", type=float, default=.1)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--occlusion", type=float, default=.75)
    parser.add_argument("--noise_m", type=float, default=.2)
    args = parser.parse_args()
    if not (0 <= args.dropout <= 1 and 0 <= args.occlusion <= 1 and 0 <= args.lead < course.GAPS
            and math.isfinite(args.noise_m) and args.noise_m >= 0 and args.duration >= 1
            and min(args.horizons) >= 1 and all(w >= 0 for w in args.handover)):
        parser.error("Invalid severity, site or timing")
    run(args)
