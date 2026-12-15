"""Straight walking training and first-episode playback diagnostics."""
import math
import torch


def sample_segments(u, commands, heading):
    """One uniform draw per segment. Keep the original mixed samples for u >= .52."""
    stand = u < .02
    straight = (u >= .02) & (u < .52)
    closed = (u >= .32) & straight
    commands[:, 0] = torch.where(straight, torch.empty_like(u).uniform_(.3, .8), commands[:, 0])
    commands[:, 1:] = torch.where(straight[:, None], 0., commands[:, 1:])
    return commands, stand, straight, closed, heading.clone()


def heading_score(current, target, active):
    error = target - current
    wrapped = torch.atan2(error.sin(), error.cos())
    return torch.exp(-torch.square(wrapped / math.radians(15))) * active


def track_straight(env):
    term = env.command_manager.get_term("base_velocity")
    return heading_score(term.robot.data.heading_w, term.heading_target, term.straight)


class Drift:
    """Measure the first episode only. Never count a simulator reset as motion."""
    def __init__(self, robot):
        self.start = robot.root_pos_w[0, :2].clone()
        self.last = robot.heading_w[0].clone()
        self.total = torch.zeros_like(self.last)
        self.peak = torch.zeros_like(self.last)
        self.xy = torch.zeros_like(self.start)
        self.max_y = torch.zeros_like(self.last)
        self.steps = 0
        self.finished = False

    def update(self, robot, reset):
        if self.finished or reset:
            self.finished = True
            return
        yaw = robot.heading_w[0]
        diff = yaw - self.last
        self.total += torch.atan2(diff.sin(), diff.cos())
        self.last.copy_(yaw)
        self.peak = torch.maximum(self.peak, self.total.abs())
        self.xy = robot.root_pos_w[0, :2] - self.start
        self.max_y = torch.maximum(self.max_y, self.xy[1].abs())
        self.steps += 1

    def summary(self, dt):
        return (f"Drift env=0 t={self.steps*dt:.2f}s x={self.xy[0].item():+.3f}m "
                f"y={self.xy[1].item():+.3f}m max_abs_y={self.max_y.item():.3f}m "
                f"yaw_change={math.degrees(self.total.item()):+.2f}deg "
                f"max_abs_yaw={math.degrees(self.peak.item()):.2f}deg reset={self.finished}")
