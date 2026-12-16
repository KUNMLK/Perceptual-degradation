"""Inspect a PRH v3 batch and optionally replay short faults near obstacle edges.
Run from the repository root. Existing logs and checkpoints are read-only.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MODES = ("student", "hard", "no_token", "no_spatial", "one_way", "prh")
DT = .02


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, records, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def phase(cfg, i):
    if cfg["fault"] == "clean":
        return "clean"
    if i < cfg["start"]:
        return "before"
    if i < cfg["start"] + cfg["duration"]:
        return "fault"
    return "after"


def first_crossing(trace, target):
    # x_m in row i is AFTER sim.step(). First affected observation is i+1.
    for i, r in enumerate(trace[:-1]):
        if float(r["x_m"]) >= target:
            return i + 1
    return None


def inspect(folder, output, site="original", target=None):
    events, report = [], []
    for path in sorted(folder.glob("*/run.json")):
        cfg = json.loads(path.read_text())
        for s in rows(path.with_name("summary.csv")):
            mode = s["mode"]
            trace = rows(path.with_name(mode + ".csv"))
            if len(trace) != int(s["steps"]) or any(int(r["step"]) != i for i, r in enumerate(trace)):
                raise ValueError(f"Incomplete {path.parent}/{mode}.csv")
            start = cfg["start"]
            x0 = float(trace[start-1]["x_m"]) if 0 < start < len(trace) else (0. if start == 0 else None)
            active = [r for r in trace if phase(cfg, int(r["step"])) == "fault"]
            low = min(trace, key=lambda r: float(r["score"]))
            tag = dict(site=site, fault=cfg["fault"], mode=mode)
            changes = []
            for i, r in enumerate(trace):
                if not int(r["switch"]):
                    continue
                where = phase(cfg, i)
                dest = r["branch"]
                changes.append(f"{i}:{dest[0].upper()}({where},q={float(r['score']):.3f},"
                               f"jump={float(r['action_jump_l2']):.3f})")
                events.append(dict(**tag, step=i, time_s=round(i*DT, 3), phase=where,
                    to=dest, score=r["score"], previous_score=trace[i-1]["score"] if i else "",
                    x_before=trace[i-1]["x_m"] if i else 0., y_before=trace[i-1]["y_m"] if i else 0.,
                    beta=r["beta"], jump=r["action_jump_l2"], token_age=r["token_age"],
                    repeat_frames=r["repeat_frames"], seconds_to_end=round((len(trace)-i)*DT, 3)))
            if len(changes) != int(s["switches"]):
                raise ValueError(f"Switch count mismatch: {path.parent}/{mode}")
            window_min = min((float(r["score"]) for r in active), default=None)
            delta = x0-target if x0 is not None and target is not None else None
            check = "" if target is None else ("missed" if delta is None else
                    "mismatch" if not -.001 <= delta <= .03 else
                    "partial" if len(active) < cfg["duration"] else "ok")
            report.append(dict(**tag, status=s["status"], x_end=s["x_m"], y_end=s["y_end_m"],
                yaw=s["yaw_change_deg"], target_x=target, actual_x=x0, position_check=check,
                start=start, fault_frames=len(active), start_branch=trace[0]["branch"],
                fault_min=window_min, full_min=low["score"], full_min_step=low["step"],
                to_blind=s["to_blind_jump"], to_student=s["to_student_jump"],
                events=" ".join(changes), source=str(path.parent)))
            if site != "original" or mode in ("prh", "no_temporal", "one_way") and cfg["fault"] != "clean":
                q = "-" if window_min is None else f"{window_min:.3f}"
                x = "-" if x0 is None else f"{x0:.3f}"
                print(f"{site:9} {cfg['fault']:10} {mode:12} {s['status']:11} "
                      f"x_end={float(s['x_m']):.2f} x0={x:>6} {check:8} Qfault={q} Qall={float(low['score']):.3f}@{low['step']} "
                      f"{' '.join(changes) or 'no switch'}")
    if not report:
        raise ValueError(f"No completed evaluations in {folder}")
    save(output/f"{site}_summary.csv", report, list(report[0]))
    save(output/f"{site}_events.csv", events, "site fault mode step time_s phase to score previous_score x_before y_before beta jump token_age repeat_frames seconds_to_end".split())


def replay(batch, output, lead):
    clean = [p for p in batch.glob("*/run.json") if json.loads(p.read_text())["fault"] == "clean"]
    if len(clean) != 1:
        raise ValueError("Expected one clean reference run")
    path = clean[0]
    cfg = json.loads(path.read_text())
    if cfg["version"] != "v3" or cfg["terrain"] != "course":
        raise ValueError("Expected a v3 course evaluation")
    env = os.environ.copy()
    src = str(Path("source/bilnd_depth_lab").resolve())
    env["PYTHONPATH"] = os.pathsep.join([src, env.get("PYTHONPATH", "")])
    sys.path.insert(0, src)
    from bilnd_depth_lab.course import GAPS, STONES
    for k, digest in zip(("blind", "student"), cfg["actors"]):
        if hashlib.sha256(Path(cfg[k]).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{k} weights changed")
    modes = {mode: rows(path.with_name(mode+".csv")) for mode in MODES}
    base = [sys.executable, "scripts/rsl_rl/eval_prh.py", "--profile", "varied", "--duration", "15"]
    for k in ("blind", "student", "prh", "mujoco_dir", "terrain", "level", "seed", "steps", "vx"):
        base.extend(["--"+k, str(cfg[k])])
    for name, edge in (("gaps", GAPS), ("stones", STONES)):
        target = edge - lead
        groups = {}
        for mode, trace in modes.items():
            step = first_crossing(trace, target)
            if step is None:
                raise ValueError(f"Clean {mode} did not reach {target:.3f} m before termination")
            groups.setdefault(step, []).append(mode)
        folder = output/name
        for step, group in groups.items():
            print(f"{name} target={target:.3f} m step={step} modes={group}", flush=True)
            for fault in ("occlusion", "blackout"):
                cmd = base + ["--start", str(step), "--output", str(folder), "--fault", fault]
                if fault == "occlusion":
                    cmd += ["--occlusion", str(cfg["occlusion"])]
                subprocess.run(cmd + ["--modes", *group], check=True, env=env)
        inspect(folder, output, name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--lead", type=float, default=.10, help="Distance before each obstacle in metres")
    args = parser.parse_args()
    if not 0 <= args.lead < 6.6:
        parser.error("Invalid lead distance")
    output = Path("logs/prh_diagnostics") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print("Diagnostics:", output.resolve(), flush=True)
    inspect(args.batch, output)
    if args.replay:
        replay(args.batch, output, args.lead)
    print("Diagnostics:", output.resolve())


if __name__ == "__main__":
    main()
