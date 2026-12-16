"""Forced Student -> Blind -> Student evaluation with independent adapter windows.

Run from the project root. Oracle switch times isolate adapter effects, not routing.
A positive gain is a reduction in J. The entry ramp is interrupted at restoration.
The cache still expires after 15 steps, even when the adapter window is longer.
"""
import argparse
from pathlib import Path

GROUPS = dict(A=(0, 0), B=(30, 0), C=(0, 30), D=(30, 30),
              E=(50, 0), F=(0, 50), G=(50, 50), H=(15, 50), I=(50, 15))


def contrasts(cost):
    # Hold one direction fixed while toggling the other. A is the shared hard control.
    a, b, c, d, e, f, g, h, i = (cost[k] for k in GROUPS)
    return dict(entry30=a-b, restore30=a-c, both30=a-d,
                entry50=a-e, restore50=a-f, both50=a-g,
                entry30_given30=c-d, restore30_given30=b-d,
                entry50_given50=f-g, restore50_given50=e-g,
                entry15_given50=f-h, restore15_given50=e-i)


def evaluate(site, sim, ctrl, burst, cmd, params, args, output):
    import eval_counterfactual as cf
    comparisons, branches = [], []
    start = round(sim.d.time / cf.DT)
    print("Site     Fault       Dur Mode    H       A       B       C       D       E       F       G       H       I")
    for duration in args.durations:
        for fault in args.faults:
            meta = dict(site=site, start_step=start, x0=sim.d.qpos[0], y0=sim.d.qpos[1],
                        duration=duration, fault=fault)
            traces = {}
            for group, windows in GROUPS.items():
                for mode in (["hard"] if group == "A" else args.modes):
                    trace = cf.rollout(sim, ctrl, burst, cmd, params, fault, duration,
                                       max(args.horizons), mode, windows)
                    traces[group, mode] = trace
                    # With identical entry settings, restoration cannot affect earlier actions.
                    ref = {0: "A", 30: "B", 50: "E"}.get(windows[0])
                    if ref and windows[1]:
                        baseline = traces[ref, "hard" if ref == "A" else mode]
                        if [r["jump"] for r in trace[:duration]] != [r["jump"] for r in baseline[:duration]]:
                            raise RuntimeError("Pre-restoration controls diverged")
            for horizon in args.horizons:
                costs = {}
                for (group, mode), trace in traces.items():
                    entry, restore = GROUPS[group]
                    sub = trace[:horizon]
                    metrics = cf.score(sub, horizon)
                    costs[group, mode] = metrics["J"]
                    post = sub[duration:]
                    branches.append(dict(**meta, horizon=horizon, group=group, mode=mode,
                                         entry_window=entry, restore_window=restore, **metrics,
                                         entry_steps=min(entry, duration, len(sub)),
                                         restore_steps=min(restore, len(post)),
                                         restored=int(bool(post)),
                                         jump_restore=post[0]["jump"] if post else "",
                                         token_entry=sum(r["token_used"] or 0 for r in sub[:duration]),
                                         token_restore=sum(r["token_used"] or 0 for r in post)))
                for mode in args.modes:
                    values = {g: costs[g, "hard" if g == "A" else mode] for g in GROUPS}
                    comparisons.append(dict(**meta, horizon=horizon, mode=mode, **values,
                                            **contrasts(values)))
                    if horizon == max(args.horizons):
                        print(f"{site:8} {fault:10} {duration:4} {mode:5} {horizon:4}" +
                              "".join(f"{v:8.4f}" for v in values.values()), flush=True)
            cf.save(output / f"{site}_branches.csv", branches)
            cf.save(output / f"{site}_comparison.csv", comparisons)
    return comparisons, branches


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("logs/bidirectional"))
    p.add_argument("--seed", type=int)
    p.add_argument("--lead", type=float, default=.1, help="Distance before gaps/stones in meters")
    p.add_argument("--sites", nargs="+", choices=("early", "gaps", "stones"), default=["gaps", "stones"])
    p.add_argument("--faults", nargs="+", choices=("clean","dropout","occlusion","noise","freeze","blackout"),
                   default=["occlusion", "blackout", "freeze"])
    p.add_argument("--modes", nargs="+", choices=("zero", "token"), default=["zero", "token"])
    p.add_argument("--durations", "--duration", nargs="+", type=int, default=[15])
    p.add_argument("--horizons", nargs="+", type=int, default=[75, 150, 300])
    p.add_argument("--dropout", type=float, default=.05)
    p.add_argument("--occlusion", type=float, default=.75)
    p.add_argument("--noise_m", type=float, default=.2)
    args = p.parse_args(argv)
    for items in (args.sites, args.faults, args.modes, args.durations, args.horizons):
        if len(items) != len(set(items)):
            p.error("Duplicate argument values")
    if min(args.durations + args.horizons) < 1 or max(args.durations) >= max(args.horizons):
        p.error("Use positive counts and include a horizon beyond the longest fault")
    if not (0 <= args.lead < float("inf") and 0 <= args.dropout <= 1 and
            0 <= args.occlusion <= 1 and 0 <= args.noise_m < float("inf")):
        p.error("Invalid site or severity")
    args.groups = GROUPS
    return args


if __name__ == "__main__":
    options = parse()
    import eval_counterfactual as cf
    if options.lead >= cf.course.GAPS:
        raise SystemExit("--lead must be smaller than the gap location")
    cf.run(options, evaluator=evaluate)
