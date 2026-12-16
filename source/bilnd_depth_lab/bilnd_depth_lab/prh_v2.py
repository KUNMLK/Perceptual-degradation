"""Action-sensitive PRH. Clean depth and fault masks are training/diagnostic data only."""
import torch
from torch import nn
import torch.nn.functional as F

from .prh import Controller, Heads, LOW, HIGH, STEPS

MODES_V2 = ("blind", "student", "hard", "hysteresis", "pixel", "no_token", "prh")


def action_quality(clean, damaged, scale):
    return torch.exp(-scale * (clean - damaged).square().mean(1, keepdim=True))


class HeadsV2(Heads):
    def __init__(self):
        super().__init__()
        # Frame differences reveal repeated frames. Motion and CNN features give context.
        self.quality[0] = nn.Conv2d(5, 16, 5, 2, 2)
        self.motion = nn.Sequential(nn.Linear(480, 32), nn.ELU())
        self.risk = nn.Sequential(nn.Linear(32 + 32 + 40 + 5, 64), nn.ELU(),
                                  nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 1))
        self.selector = nn.Conv2d(32, 1, 1)


class ControllerV2(Controller):
    def __init__(self, blind, student, heads, mode="prh", scale=10.):
        super().__init__(blind, student, heads)
        if mode not in MODES_V2:
            raise ValueError(mode)
        self.mode, self.scale = mode, scale

    def step(self, p, depth, *, supervision=None, reference=None, teacher_gate=False, clean_grid=None):
        n = len(p)
        if self.visual is None:
            self.visual = p.new_zeros(n, 1, dtype=torch.bool)
            self.valid = self.visual.clone()
            self.previous = p.new_zeros(n, 29)
            self.remaining = p.new_zeros(n, 1)
            self.age = p.new_zeros(n, 1)
            self.token = p.new_zeros(n, 32)
        frames = depth.reshape(n, 3, 38, 64)
        delta = frames.diff(dim=1).abs()
        with torch.no_grad():
            b = self.blind(p)
            norm = self.student.norm(p)
            features = self.student.cnn(frames)
            v = self.student.head(torch.cat((norm, features), 1))
            grid = features.reshape(n, 32, 5, 8)
        logits = self.heads.quality(torch.cat((frames, delta), 1))
        weights = logits.sigmoid()
        pixel = weights.mean((2, 3))
        zeros = (frames == 0).float().mean((2, 3))
        context = torch.cat((self.heads.motion(norm), grid.mean((2, 3)), weights.flatten(1),
                             zeros, delta.mean((2, 3))), 1)
        risk_logits = self.heads.risk(context)
        predicted = risk_logits.sigmoid()
        score = (pixel if self.mode == "pixel" else predicted).detach()
        target_q = None
        if supervision is not None:
            if reference is None or clean_grid is None:
                raise ValueError("Training requires a clean Student action and feature grid")
            target_q = action_quality(reference.detach(), v, self.scale)
        if teacher_gate and target_q is None:
            raise ValueError("Teacher gate is for training only")
        gate = target_q if teacher_gate else score
        visual = torch.where(self.visual, gate > LOW, gate >= HIGH)
        if self.mode == "hard":
            visual = gate >= .6
        if self.mode in ("blind", "student"):
            visual = torch.full_like(visual, self.mode == "student")
        switched = self.valid & (visual != self.visual)

        # Learn spatial attention by reconstructing the frozen Student's reliable
        # feature summary. Cache detached tokens across independent optimizer steps.
        keep = weights.detach() * (weights.detach() >= .5)
        attention = self.heads.selector(grid).sigmoid() * keep
        token = (grid * attention).sum((2, 3)) / attention.sum((2, 3)).clamp_min(1e-6)
        fresh = visual & (gate >= HIGH) & (keep.sum((2, 3)) > 0)
        self.age = torch.where(fresh, 0., self.age + 1)
        self.token = torch.where(fresh, token.detach(), self.token)
        self.token.masked_fill_(self.age > STEPS, 0.)
        self.remaining = torch.where(switched & ~visual, float(STEPS), self.remaining)
        self.remaining.masked_fill_(visual, 0.)
        beta = self.remaining / STEPS
        memory = torch.zeros_like(self.token) if self.mode == "no_token" else self.token
        residual = self.heads.adapter(torch.cat((norm, memory, b, self.previous, beta), 1))
        handover = b + beta * residual
        fallback = b if self.mode in ("hard", "hysteresis") else handover
        action = torch.where(visual, v, fallback).detach()
        jump = torch.where(self.valid, (action - self.previous).norm(dim=1, keepdim=True), 0.)
        out = dict(score=score, pixel=pixel.detach(), predicted=predicted.detach(), student=v,
                   visual=visual, switched=switched, beta=beta, jump=jump, loss=None)
        if supervision is not None:
            target = b + beta * (.65 * self.previous + .35 * reference.detach() - b).clamp(-1, 1)
            active = (beta > 0).float()
            fit = (handover - target).square().mean(1, keepdim=True)
            smooth = (handover - self.previous).square().mean(1, keepdim=True)
            adapter = ((fit + .2 * beta * smooth) * active).sum() / active.sum().clamp_min(1)
            desired = (clean_grid.detach() * supervision).sum((2, 3)) / supervision.sum((2, 3)).clamp_min(1e-6)
            token_loss = F.smooth_l1_loss(token, desired)
            local = F.binary_cross_entropy_with_logits(logits, supervision)
            global_loss = F.binary_cross_entropy_with_logits(risk_logits, target_q)
            out.update(loss=local + global_loss + token_loss + adapter, target=target_q,
                       adapter_loss=adapter.detach(), token_loss=token_loss.detach())
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.token = torch.where(visual | (self.remaining > 0), self.token, 0.)
        self.previous, self.visual, self.valid = action, visual, torch.ones_like(visual)
        return action, out


class Bursts:
    """Alternate independent clean and degraded segments. Parameters stay fixed per burst."""
    def __init__(self, seed, device):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.stack = None

    def sample(self, reset):
        reset = reset.flatten().bool()
        n, device = len(reset), reset.device
        if not hasattr(self, "remaining"):
            self.remaining = torch.zeros_like(reset, dtype=torch.long)
            self.kind = torch.zeros_like(self.remaining)
            self.params = torch.zeros(n, 4, device=device)
        change = (self.remaining == 0) | reset
        u = torch.rand(n, 7, device=device, generator=self.rng)
        start = (self.kind == 0) & ~reset
        self.kind = torch.where(change, start.long() * (1 + (u[:, 0]*5).long()), self.kind)
        duration = torch.where(start, 5 + (u[:, 1]*146).long(), 15 + (u[:, 1]*86).long())
        self.remaining = torch.where(change, duration, self.remaining) - 1
        # Half of dropout bursts sample 0.5–10% and half 10–100%.
        drop = torch.where(u[:, 2] < .5, .005 + .095*u[:, 3], .1 + .9*u[:, 3])
        params = torch.stack((drop, .01 + .49*u[:, 4], .05 + .85*u[:, 5], u[:, 6]), 1)
        self.params = torch.where(change[:, None], params, self.params)
        return self.kind

    def apply(self, clean, kind, reset, params=None, valid=None):
        x = clean.reshape(-1, 3, 38, 64)[:, -1:]
        k = kind.reshape(-1, 1, 1, 1)
        reset = reset.bool().reshape_as(k)
        if self.stack is None:
            self.stack = x.expand(-1, 3, -1, -1)
            reset = torch.ones_like(reset)
        drop, sigma, width, offset = (self.params if params is None else params).reshape(-1, 4, 1, 1, 1).unbind(1)
        # Isaac Lab encodes out-of-range rays at max distance. MuJoCo supplies its valid mask.
        valid = (x < 1.) if valid is None else valid.reshape_as(x).bool()
        rnd = torch.rand(x.shape, device=x.device, generator=self.rng)
        noise = torch.randn(x.shape, device=x.device, generator=self.rng) * (sigma / 3.)
        col = torch.arange(64, device=x.device)
        size = (width * 64).round()
        left = ((64 - size) * offset).round()
        stripe = (col >= left) & (col < left + size)
        missing = ((k == 1) & valid & (rnd < drop)) | ((k == 2) & stripe) | (k == 5)
        y = torch.where((k == 3) & valid, (x + noise).clamp(0., 1.), x)
        y = torch.where((k == 4) & ~reset, self.stack[:, -1:], y).masked_fill(missing, 0.)
        self.stack = torch.where(reset, y.expand(-1, 3, -1, -1),
                                 torch.cat((self.stack[:, 1:], y), 1))
        good = (~missing & ((y - x).abs() < .06)).float()
        return self.stack.flatten(1), F.adaptive_avg_pool2d(good, (5, 8))
