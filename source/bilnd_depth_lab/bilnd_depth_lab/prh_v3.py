"""PRH v3. Only the training loop has access to future outcomes and clean references."""
from collections import deque
import math
import torch
from torch import nn
import torch.nn.functional as F

from .prh import Controller, LOW, HIGH, STEPS
from .prh_v2 import HeadsV2, MODES_V2, Bursts, action_quality

OPTIONS = ("no_future", "no_temporal", "no_spatial", "one_way")
MODES_V3 = MODES_V2 + OPTIONS


class FutureLabels:
    """Discounted targets from uninterrupted Student trajectories only."""
    def __init__(self, horizon, gamma=.97):
        if not 1 <= horizon <= 150:
            raise ValueError("risk_horizon must be in [1, 150]")
        self.rows = deque(maxlen=horizon)
        self.gamma = gamma

    def push(self, context, cost, kind, done, fall):
        self.rows.append(tuple(x.detach().clone() for x in (context, cost, kind, done, fall)))
        if len(self.rows) < self.rows.maxlen:
            return None
        state = self.rows[0][0]
        costs, kinds, ends, falls = [torch.stack([row[j] for row in self.rows]) for j in range(1, 5)]
        # Include terminal cost, exclude every sample beyond termination or a fault transition.
        inside = (kinds == kinds[:1]).cumprod(0).bool()
        alive = torch.cat((torch.ones_like(ends[:1]), (~ends[:-1]).cumprod(0).bool()))
        mask = inside & alive
        discount = self.gamma ** torch.arange(len(self.rows), device=cost.device)[:, None]
        w = mask * discount
        risk = (w * costs).sum(0) / w.sum(0)
        risk += 4. * (w * falls).amax(0)
        return state, torch.exp(-risk[:, None])


class HeadsV3(HeadsV2):
    def __init__(self):
        super().__init__()
        # Eight extra temporal features, including four spatial missing fractions.
        self.risk[0] = nn.Linear(117, 64)
        self.future = nn.Sequential(nn.Linear(480 + 85, 96), nn.ELU(),
                                    nn.Linear(96, 48), nn.ELU(), nn.Linear(48, 1))
        self.project = nn.Conv2d(32, 8, 1)
        self.adapter[0] = nn.Linear(480 + 32 + 58 + 2, 128)

    def summarize(self, grid, keep, spatial):
        weights = self.selector(grid).sigmoid() * keep
        size = (2, 2) if spatial else (1, 1)
        pooled = F.adaptive_avg_pool2d(self.project(grid) * weights, size).expand(-1, -1, 2, 2)
        mass = F.adaptive_avg_pool2d(weights, size).expand(-1, -1, 2, 2)
        return (pooled / mass.clamp_min(1e-6)).flatten(1)


class ControllerV3(Controller):
    def __init__(self, blind, student, heads, mode="prh", scale=10., disabled=()):
        super().__init__(blind, student, heads)
        if mode not in MODES_V3 or set(disabled) - set(OPTIONS):
            raise ValueError("Invalid v3 configuration")
        self.handover_steps = STEPS  # Independent of token lifetime.
        self.mode, self.scale, self.disabled = mode, scale, tuple(disabled)

    def off(self, key):
        return self.mode == key or key in self.disabled

    def reset(self, done=None):
        if done is None or self.visual is None:
            self.visual = None
            return
        mask = done.bool().flatten()
        for name in self.buffers:
            getattr(self, name)[mask] = 0

    def init_state(self, p):
        self.buffers = dict(visual=(1,), valid=(1,), previous=(29,), remaining=(1,),
                            age=(1,), cache=(32, 5, 8), keep=(1, 5, 8),
                            repeated=(1,), missing=(1,))
        for name, shape in self.buffers.items():
            value = p.new_zeros((len(p), *shape))
            setattr(self, name, value.bool() if name in ("visual", "valid") else value)

    def step(self, p, depth, *, supervision=None, reference=None, probe=None, warmup=False, practice=None):
        if self.visual is None:
            self.init_state(p)
        n = len(p)
        frames = depth.reshape(n, 3, 38, 64)
        delta = frames.diff(dim=1).abs()
        with torch.no_grad():
            b = self.blind(p)
            norm = self.student.norm(p)
            features = self.student.cnn(frames)
            v = self.student.head(torch.cat((norm, features), 1))
            grid = features.reshape(n, 32, 5, 8)
            zeros = (frames == 0).float()
            fractions = zeros.mean((2, 3))
            diff = delta.mean((2, 3))
            same = (diff[:, -1:] < 1e-6) & self.valid
            self.repeated = torch.where(same, (self.repeated + 1).clamp_max(150), 0.)
            self.missing = .9 * self.missing + .1 * fractions[:, -1:]
            # Term-major 5-frame history: latest scaled body angular and joint velocities.
            motion = p[:, 12:15].norm(dim=1, keepdim=True) + p[:, 306:335].abs().mean(1, keepdim=True)
            duration = (self.repeated / 25.).clamp_max(1.)
            blocks = F.adaptive_avg_pool2d(zeros[:, -1:], (2, 2)).flatten(1)
            extra = torch.cat((duration, same.float(), motion * duration, self.missing, blocks), 1)
            if self.off("no_temporal"):
                extra = torch.zeros_like(extra)
        logits = self.heads.quality(torch.cat((frames, delta), 1))
        weights = logits.detach().sigmoid()
        pixel = weights.mean((2, 3))
        cues = torch.cat((grid.mean((2, 3)), weights.flatten(1), fractions, diff, extra), 1)
        context = torch.cat((norm, cues), 1).detach()
        instant = self.heads.risk(torch.cat((self.heads.motion(norm), cues), 1))
        predicted = instant.detach().sigmoid()
        with torch.no_grad():
            future = self.heads.future(context).sigmoid()
        score = predicted if self.off("no_future") else future
        if self.mode == "pixel":
            score = pixel
        gate = score
        if warmup:
            gate = action_quality(reference.detach(), v, self.scale)
            if practice is not None:
                gate = torch.where(practice, 0., gate)
        visual = torch.where(self.visual, gate > LOW, gate >= HIGH)
        if self.mode == "hard":
            visual = gate >= .6
        if self.mode in ("student", "blind"):
            visual = torch.full_like(visual, self.mode == "student")
        if probe is not None:
            visual = visual | probe
        switched = self.valid & (visual != self.visual)
        start = switched & (~visual | (not self.off("one_way")))
        self.remaining = torch.where(switched, start.float() * self.handover_steps, self.remaining)
        if self.mode in ("blind", "student", "hard", "hysteresis"):
            self.remaining.zero_()
        beta = self.remaining / self.handover_steps
        # Retain the pre-switch grid, recompute attention so handover gradients reach
        # selector and projection. Do not overwrite it with damaged or recovering frames.
        update = visual & (gate >= HIGH) & (beta == 0) & (pixel >= .5)
        self.age = torch.where(update, 0., self.age + 1)
        self.cache = torch.where(update[:, :, None, None], grid, self.cache)
        self.keep = torch.where(update[:, :, None, None], weights * (weights >= .5), self.keep)
        expired = self.age > STEPS
        self.keep = self.keep.masked_fill(expired[:, :, None, None], 0.)
        self.cache = self.cache.masked_fill(expired[:, :, None, None], 0.)
        token = self.heads.summarize(self.cache, self.keep, not self.off("no_spatial"))
        if self.mode == "no_token":
            token = torch.zeros_like(token)
        base = torch.where(visual, v, b)
        direction = visual.float() * 2 - 1
        inputs = torch.cat((norm, token, base, self.previous, beta, direction), 1)
        corrected = base + beta * self.heads.adapter(inputs)
        action = corrected.detach()
        jump = torch.where(self.valid, (action - self.previous).norm(dim=1, keepdim=True), 0.)
        out = dict(student=v, predicted=predicted, score=score, pixel=pixel, future=future,
                   context=context, repeated=self.repeated, age=self.age, beta=beta,
                   visual=visual, jump=jump, switched=switched)
        if supervision is not None:
            target = action_quality(reference.detach(), v, self.scale)
            desired = base + beta * (.65 * self.previous + .35 * reference.detach() - base).clamp(-1, 1)
            fit = (corrected - desired).square().mean(1, keepdim=True)
            smooth = (corrected - self.previous).square().mean(1, keepdim=True)
            active = (beta > 0).float()
            adapter = ((fit + .2 * beta * smooth) * active).sum() / active.sum().clamp_min(1)
            loss = F.binary_cross_entropy_with_logits(logits, supervision)
            loss = loss + F.binary_cross_entropy_with_logits(instant, target) + adapter
            out.update(loss=loss, adapter=adapter.detach(), target=target)
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.previous, self.visual, self.valid = action, visual, torch.ones_like(visual)
        return action, out


def tracking_error(robot, command, ids):
    # Evaluate in the heading frame against the command that caused this step.
    yaw = robot.heading_w[ids]
    x, y = robot.root_lin_vel_w[ids, :2].unbind(1)
    vel = torch.stack((yaw.cos()*x + yaw.sin()*y, -yaw.sin()*x + yaw.cos()*y), 1)
    speed = (vel - command[:, :2]).square().sum(1)
    turn = (robot.root_ang_vel_w[ids, 2] - command[:, 2]).square()
    tilt = robot.projected_gravity_b[ids, :2].square().sum(1)
    return 2.*speed + .5*turn + 4.*tilt


def train_v3(env, args, log):
    from torch.utils.tensorboard import SummaryWriter
    from .prh import load_pair
    disabled = tuple(k for k in OPTIONS if getattr(args, k, False))
    ctrl, cfg, identity = load_pair(args.blind, args.student, env.device, version="v3",
                                    scale=args.action_scale, disabled=disabled)
    robot = env.unwrapped.scene["robot"]
    if cfg["joint_names"] != list(robot.joint_names):
        raise ValueError("Joint order mismatch")
    opt = torch.optim.Adam(ctrl.heads.parameters(), lr=3e-4)
    p, info = env.get_observations()
    n = len(p)
    if n < 2:
        raise ValueError("v3 needs at least two environments")
    m = n // 2
    # Terrain types can be grouped by environment index. Shuffle the two cohorts.
    order = torch.randperm(n, device=p.device)
    ids, routed = order[:m], order[m:]
    probe = torch.zeros(n, 1, device=p.device, dtype=torch.bool)
    probe[ids] = True
    practice = torch.zeros_like(probe)
    practice[routed[::2]] = True
    done = torch.ones(n, dtype=torch.bool, device=p.device)
    faults = Bursts(args.seed, env.device)
    labels = FutureLabels(args.risk_horizon)
    baseline = p.new_zeros(m)
    keys = ("loss", "action_mae", "pixel_mae", "adapter_loss", "future_mae", "future_target",
            "future_pred", "to_blind_rate", "to_student_rate", "handover_fraction", "fault_fraction")
    print(f"PRH v3 | Student probes={m} routed={n-m} H={args.risk_horizon} disabled={disabled}", flush=True)
    with SummaryWriter(str(log)) as writer:
        for i in range(args.max_iterations):
            stats = []
            warmup = i < max(1, args.max_iterations // 3)
            for _ in range(24):
                clean = info["observations"]["depth"]
                kind = faults.sample(done)
                damaged, local = faults.apply(clean, kind, done)
                with torch.no_grad():
                    ref = ctrl.student(p, clean)
                    cmd = env.unwrapped.command_manager.get_command("base_velocity")[ids]
                action, out = ctrl.step(p, damaged, supervision=local, reference=ref,
                                        probe=probe, warmup=warmup, practice=practice & (kind[:, None] != 0))
                p, _, done, info = env.step(action)
                done = done.bool().flatten()
                with torch.no_grad():
                    end = done[ids]
                    timeout = info.get("time_outs")
                    fall = end if timeout is None else end & ~timeout[ids].bool().flatten()
                    error = tracking_error(robot.data, cmd, ids)
                    # Never use post-reset robot state as terminal observation.
                    fault = kind[ids] != 0
                    excess = torch.where(fault & ~end, (error - baseline).clamp(0, 4), 0.)
                    baseline = torch.where(fault, baseline, .9*baseline + .1*error)
                    baseline.masked_fill_(end, 0.)
                    diff = (ref[ids] - out["student"][ids]).square().mean(1)
                    cost = args.action_scale * diff + excess
                    delayed = labels.push(out["context"][ids], cost, kind[ids], end, fall & fault)
                loss = out["loss"]
                metrics = [loss.new_full((), float("nan"))] * 3
                if delayed is not None and "no_future" not in disabled:
                    state, target = delayed
                    logits = ctrl.heads.future(state)
                    loss = loss + F.binary_cross_entropy_with_logits(logits, target)
                    pred = logits.detach().sigmoid()
                    metrics = [(pred - target).abs().mean(), target.mean(), pred.mean()]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ctrl.heads.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                switched, visual = out["switched"][routed], out["visual"][routed]
                stats.append(torch.stack([loss.detach(), (out["predicted"]-out["target"]).abs().mean(),
                    (out["pixel"]-local.mean((2, 3))).abs().mean(), out["adapter"], *metrics,
                    (switched & ~visual).float().mean(), (switched & visual).float().mean(),
                    (out["beta"][routed] > 0).float().mean(), (kind != 0).float().mean()]))
                ctrl.reset(done)
            values = torch.stack(stats).nanmean(0).tolist()
            for key, value in zip(keys, values):
                if math.isfinite(value):
                    writer.add_scalar("PRH3/" + key, value, i+1)
            writer.add_scalar("PRH3/teacher_gate", int(warmup), i+1)
            future = f"{values[4]:.4f}" if math.isfinite(values[4]) else "pending/off"
            print(f"PRH v3 {i+1}/{args.max_iterations} loss={values[0]:.4f} "
                  f"future MAE={future} handover={values[9]:.3f}", flush=True)
            if (i+1) % 100 == 0 or i+1 == args.max_iterations:
                path = log / f"prh_{i+1}.pt"
                torch.save(dict(version="v3", disabled=disabled, action_scale=ctrl.scale,
                                horizon=args.risk_horizon, actors=identity, iteration=i+1,
                                joints=cfg["joint_names"], heads=ctrl.heads.state_dict()), path)
                print("Saved", path.resolve(), flush=True)
