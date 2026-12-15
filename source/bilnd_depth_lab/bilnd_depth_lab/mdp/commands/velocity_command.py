# Adapted for bilnd_depth_lab from Unitree RL Lab. See NOTICE for changes and attribution.
from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import RewardTermCfg
import torch
from ...straight import sample_segments, track_straight


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


class StraightVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.straight = torch.zeros_like(self.is_heading_env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        u = torch.rand(len(env_ids), device=self.device)
        commands, stand, straight, closed, target = sample_segments(
            u, self.vel_command_b[env_ids], self.robot.data.heading_w[env_ids])
        self.vel_command_b[env_ids] = commands
        self.is_standing_env[env_ids] = stand
        self.straight[env_ids] = straight
        self.is_heading_env[env_ids] = closed
        self.heading_target[env_ids] = target


def enable_straight_training(cfg):
    cmd = cfg.commands.base_velocity
    cmd.class_type = StraightVelocityCommand
    cmd.heading_command = True
    cmd.heading_control_stiffness = .5
    # Targets are replaced with the current heading at each segment boundary.
    cmd.ranges.heading = (0., 0.)
    cfg.rewards.track_ang_vel_z.weight = 2.
    cfg.rewards.straight_heading = RewardTermCfg(func=track_straight, weight=.5)
