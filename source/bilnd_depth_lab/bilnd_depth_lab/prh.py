"""PRH for two frozen G1 actors. Depth is normalized to [0, 1]."""
import torch
from torch import nn
import math
import torch.nn.functional as F

LOW, HIGH, STEPS = .45, .75, 15
MODES = ("blind", "student", "hard", "hysteresis", "no_token", "prh")


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.quality = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ELU(),
            nn.Conv2d(16, 24, 3, 2, 1), nn.ELU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.ELU(), nn.Conv2d(32, 1, 1))
        # Proprioception, cached token, blind action, previous command, remaining time.
        self.adapter = nn.Sequential(nn.Linear(480 + 32 + 58 + 1, 128), nn.ELU(),
                                     nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 29), nn.Tanh())


class Controller:
    """One state per simulation. No ground truth or corruption flags at inference."""
    def __init__(self, blind, student, heads, mode="prh"):
        if mode not in MODES:
            raise ValueError(mode)
        self.blind = blind.eval().requires_grad_(False)
        self.student = student.eval().requires_grad_(False)
        self.heads, self.mode = heads, mode
        self.visual = None

    def reset(self, done=None):
        if done is None:
            self.visual = None
            return
        ids = done.bool().reshape(-1)
        for tensor in (self.visual, self.valid, self.token, self.age, self.remaining, self.previous):
            tensor[ids] = 0

    def step(self, p, depth, *, supervision=None, reference=None):
        n = len(p)
        if self.visual is None:
            self.visual = p.new_zeros(n, 1, dtype=torch.bool)
            self.valid = self.visual.clone()
            self.previous = p.new_zeros(n, 29)
            self.remaining = p.new_zeros(n, 1)
            self.age = p.new_zeros(n, 1)
            self.token = p.new_zeros(n, 32)
        frames = depth.reshape(n, 3, 38, 64)
        logits = self.heads.quality(frames)
        weights = logits.detach().sigmoid()
        score = weights.mean((2, 3))
        # During training only, use labels to expose the adapter to switches
        # before the reliability network has learned to discriminate failures.
        gate = score if supervision is None else supervision.mean((2, 3))
        visual = torch.where(self.visual, gate > LOW, gate >= HIGH)
        if self.mode == "hard":
            visual = gate >= .6
        if self.mode in ("blind", "student"):
            visual = torch.full_like(visual, self.mode == "student")
        switched = self.valid & (visual != self.visual)
        with torch.no_grad():
            b = self.blind(p)
            features = self.student.cnn(frames)
            norm = self.student.norm(p)
            v = self.student.head(torch.cat((norm, features), 1))
            keep = weights * (weights >= .5)
            token = (features.reshape(n, 32, 5, 8) * keep).sum((2, 3)) / keep.sum((2, 3)).clamp_min(1)
            fresh = visual & (gate >= HIGH)
            self.age = torch.where(fresh, 0., self.age + 1)
            self.token = torch.where(fresh, token, self.token)
            self.token.masked_fill_(self.age > STEPS, 0.)
        start = switched & ~visual
        self.remaining = torch.where(start, float(STEPS), self.remaining)
        self.remaining.masked_fill_(visual, 0)
        beta = self.remaining / STEPS
        memory = self.token if self.mode != "no_token" else torch.zeros_like(self.token)
        residual = self.heads.adapter(torch.cat((norm, memory, b, self.previous, beta), 1))
        handover = b + beta * residual
        fallback = handover if self.mode in ("no_token", "prh") else b
        action = torch.where(visual, v, fallback)
        jump = torch.linalg.vector_norm(action.detach() - self.previous, dim=1, keepdim=True)
        jump = torch.where(self.valid, jump, 0.)
        loss = None
        if supervision is not None:
            # Match the previous executed action at the boundary; recover blind control.
            target = b + beta * (self.previous - b).clamp(-1, 1)
            if reference is not None:
                target = target + .35 * beta * (reference - self.previous).clamp(-1, 1)
            active = (beta > 0).float()
            mse = ((handover - target).square().mean(1, keepdim=True) * active).sum() / active.sum().clamp_min(1)
            loss = F.binary_cross_entropy_with_logits(logits, supervision) + mse
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.token = torch.where(visual | (self.remaining > 0), self.token, 0.)
        self.previous = action.detach()
        self.visual = visual
        self.valid = torch.ones_like(visual)
        return self.previous, dict(score=score, visual=visual, switched=switched,
                                   beta=beta, jump=jump, loss=loss)


class Faults:
    """Stateful degradation of the newest frame. Never rewrite old frames."""
    def __init__(self, seed, device):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.stack = None

    def apply(self, clean, kind, reset):
        # kind per environment: 0 clean, 1 dropout, 2 occlusion, 3 noise, 4 freeze, 5 blackout
        x = clean.reshape(-1, 3, 38, 64)[:, -1:]
        kind = kind.view(-1, 1, 1, 1)
        reset = reset.bool().view(-1, 1, 1, 1)
        if self.stack is None:
            self.stack = x.expand(-1, 3, -1, -1)
            reset = torch.ones_like(reset)
        rnd = torch.rand(x.shape, device=x.device, generator=self.rng)
        col = torch.arange(64, device=x.device)
        missing = ((kind == 1) & (rnd < .75)) | ((kind == 2) & (col >= 8) & (col < 56)) | (kind == 5)
        noisy = torch.randn(x.shape, device=x.device, generator=self.rng) * .12
        y = torch.where(kind == 3, (x + noisy).clamp(0, 1), x)
        frozen = (kind == 4) & ~reset
        y = torch.where(frozen, self.stack[:, -1:], y).masked_fill(missing, 0.)
        self.stack = torch.where(reset, y.expand(-1, 3, -1, -1),
                                 torch.cat((self.stack[:, 1:], y), 1))
        # Label actual depth discrepancies; static repeated frames can remain useful.
        good = (~missing & ((y-x).abs() < .06)).float()
        return self.stack.flatten(1), F.adaptive_avg_pool2d(good, (5, 8))


def compatible(a, b):
    """Allow float32 round-off in exported metadata, never reorder observations."""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(compatible(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compatible(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
    return a == b


def load_pair(blind_file, student_file, device, mode="prh", checkpoint=None, *, version="v1", scale=10., disabled=()):
    from .deployment import load_policy, digest
    if any(p.suffix.lower() != ".pt" for p in (blind_file, student_file)):
        raise ValueError("PRH requires Blind and Student .pt checkpoints for CNN feature access")
    blind, bc = load_policy("blind", blind_file)
    student, sc = load_policy("student", student_file)
    for field in ("joint_names", "observations", "actions", "step_dt", "default_joint_pos",
                  "stiffness", "damping", "effort_limit"):
        if not compatible(bc[field], sc[field]):
            raise ValueError(f"Blind and Student deployment mismatch: {field}")
    identity = [digest(blind_file), digest(student_file)]
    if checkpoint:
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        if ck["actors"] != identity or ck["joints"] != sc["joint_names"]:
            raise ValueError("PRH was trained with a different actor pair or joint order")
        version = ck.get("version", "v1")
        scale = ck.get("action_scale", scale)
    if version == "v3":
        from .prh_v3 import ControllerV3, HeadsV3
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid action reliability scale")
        ctrl = ControllerV3(blind.to(device), student.to(device), HeadsV3().to(device), mode,
                            scale, ck["disabled"] if checkpoint else disabled)
        ctrl.horizon = ck["horizon"] if checkpoint else None
    elif version == "v2":
        from .prh_v2 import ControllerV2, HeadsV2
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid action reliability scale")
        ctrl = ControllerV2(blind.to(device), student.to(device), HeadsV2().to(device), mode, scale)
    elif version == "v1":
        ctrl = Controller(blind.to(device), student.to(device), Heads().to(device), mode)
    else:
        raise ValueError(f"Unknown PRH version: {version}")
    ctrl.version = version
    if checkpoint:
        ctrl.heads.load_state_dict(ck["heads"])
    return ctrl, sc, identity


def train(env, args, log):
    from torch.utils.tensorboard import SummaryWriter
    torch.manual_seed(args.seed)
    device = env.device
    version = getattr(args, "prh_version", "v1")
    if version == "v3":
        from .prh_v3 import train_v3
        return train_v3(env, args, log)
    v2 = version == "v2"
    ctrl, cfg, identity = load_pair(args.blind, args.student, device, version=version,
                                    scale=getattr(args, "action_scale", 10.))
    if cfg["joint_names"] != list(env.unwrapped.scene["robot"].joint_names):
        raise ValueError("The training environment uses a different joint order")
    opt = torch.optim.Adam(ctrl.heads.parameters(), lr=3e-4)
    p, info = env.get_observations()
    if v2:
        from .prh_v2 import Bursts
        faults = Bursts(args.seed, device)
    else:
        faults = Faults(args.seed, device)
    n = len(p)
    phase = torch.randint(0, 100, (n,), device=device)
    done = torch.ones(n, dtype=torch.bool, device=device)
    with SummaryWriter(str(log)) as writer:
        for i in range(args.max_iterations):
            stats = []
            for _ in range(24):
                clean = info["observations"]["depth"]
                # Independent 2 s periods, 0.8 s fault bursts. Rotate all five fault types.
                kind = faults.sample(done) if v2 else torch.where(phase % 100 < 60, 0, 1 + (phase // 100) % 5)
                damaged, labels = faults.apply(clean, kind, done)
                with torch.no_grad():
                    if v2:
                        clean_grid = ctrl.student.cnn(clean.reshape(-1, 3, 38, 64))
                        reference = ctrl.student.head(torch.cat((ctrl.student.norm(p), clean_grid), 1))
                    else:
                        reference = ctrl.student(p, clean)
                extras = dict(teacher_gate=i < max(1, args.max_iterations // 3),
                              clean_grid=clean_grid.reshape(-1, 32, 5, 8)) if v2 else {}
                action, out = ctrl.step(p, damaged, supervision=labels, reference=reference, **extras)
                opt.zero_grad(set_to_none=True)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(ctrl.heads.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                target = out["target"] if v2 else labels.mean((2, 3))
                row = [out["loss"].detach(), (out["score"]-target).abs().mean(),
                       out["switched"].float().mean(), out["jump"].mean()]
                if v2:
                    row.extend([(out["pixel"] - labels.mean((2, 3))).abs().mean(),
                                out["adapter_loss"], out["token_loss"], (kind != 0).float().mean(),
                                (out["beta"] > 0).float().mean()])
                stats.append(torch.stack(row))
                p, _, done, info = env.step(action)
                ctrl.reset(done)
                phase += 1
            values = torch.stack(stats).mean(0).tolist()
            names = ("loss", "quality_mae", "label_switch_rate", "action_jump")
            if v2:
                names = ("loss", "action_mae", "switch_rate", "action_jump", "pixel_mae",
                         "adapter_loss", "token_loss", "fault_fraction", "handover_fraction")
                writer.add_scalar("PRH/teacher_gate", int(extras["teacher_gate"]), i+1)
            for name, value in zip(names, values):
                writer.add_scalar("PRH/" + name, value, i + 1)
            print(f"PRH {i+1}/{args.max_iterations}  loss={values[0]:.5f}  quality MAE={values[1]:.4f}", flush=True)
            if (i + 1) % 100 == 0 or i + 1 == args.max_iterations:
                path = log / f"prh_{i+1}.pt"
                metadata = dict(version="v2", action_scale=ctrl.scale) if v2 else {}
                torch.save(dict(**metadata, heads=ctrl.heads.state_dict(), actors=identity,
                                joints=cfg["joint_names"], iteration=i+1), path)
                print("Saved", path.resolve(), flush=True)
