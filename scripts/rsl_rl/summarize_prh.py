"""Combine one paired evaluation batch. Blank fields indicate unobserved events."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def summarize(folder):
    records = []
    for path in sorted(folder.glob("*/summary.csv")):
        cfg = json.loads(path.with_name("run.json").read_text())
        with path.open() as stream:
            for row in csv.DictReader(stream):
                with path.with_name(row["mode"] + ".csv").open() as data:
                    trace = list(csv.DictReader(data))
                window = [r for r in trace if cfg["start"] <= int(r["step"]) < cfg["start"] + cfg["duration"]]
                record = {key: cfg[key] for key in ("fault", "level", "seed", "start", "duration")}
                record.update(row, window_frames=len(window), source=path.parent.name)
                for key in ("score", "action_target", "future_score"):
                    values = [float(r[key]) for r in window if r.get(key)]
                    record[key+"_min"] = min(values) if values else ""
                for branch in ("blind", "student"):
                    # Compare only complete windows without another switch.
                    windows = [trace[i:i+15] for i, r in enumerate(trace)
                               if r["branch"] == branch and int(r["switch"])]
                    good = [w for w in windows if len(w) == 15 and all(t["branch"] == branch for t in w)]
                    record[branch+"_n15"] = len(good)
                    record[branch+"_jump15"] = mean(float(t["action_jump_l2"]) for w in good for t in w) if good else ""
                records.append(record)
    if not records:
        raise ValueError(f"No evaluation results in {folder}")
    output = folder/"comparison.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{'Fault':12} {'Mode':14} {'Status':12} {'X(m)':>6} {'Switch':>7} {'Q_min':>8} {'To_B':>8} {'To_S':>8}")
    for r in records:
        values = [f"{float(r[k]):8.3f}" if r[k] != "" else "       -" for k in
                  ("score_min", "to_blind_jump", "to_student_jump")]
        print(f"{r['fault']:12} {r['mode']:14} {r['status']:12} {float(r['x_m']):6.2f} {r['switches']:>7}", *values)
    print("Comparison:", output.resolve())


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
