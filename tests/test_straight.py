import math
from types import SimpleNamespace
import unittest

import torch
from bilnd_depth_lab.straight import Drift, heading_score, sample_segments


class StraightTests(unittest.TestCase):
    def test_sampling(self):
        u = (torch.arange(1000) + .5) / 1000
        raw = torch.full((1000, 3), -.2)
        yaw = torch.linspace(-3, 3, 1000)
        cmd, stand, straight, closed, ref = sample_segments(u, raw.clone(), yaw)
        self.assertEqual([int(x.sum()) for x in (stand, straight, closed)], [20, 500, 200])
        self.assertFalse((closed & ~straight | stand & straight).any())
        self.assertTrue(((cmd[straight, 0] >= .3) & (cmd[straight, 0] <= .8)).all())
        self.assertFalse(cmd[straight, 1:].any())
        torch.testing.assert_close(cmd[~straight], raw[~straight])
        torch.testing.assert_close(ref, yaw)

    def test_reward(self):
        angles = torch.deg2rad(torch.tensor([0., 15., -179., 0.]))
        target = torch.deg2rad(torch.tensor([0., 0., 179., 0.]))
        score = heading_score(angles, target, torch.tensor([True, True, True, False]))
        torch.testing.assert_close(score, torch.tensor([1., math.exp(-1), math.exp(-(2/15)**2), 0.]))

    def test_reset(self):
        data = SimpleNamespace(root_pos_w=torch.tensor([[5., 2., 1.]]),
                               heading_w=torch.tensor([math.radians(179)]))
        drift = Drift(data)
        data.heading_w.neg_()
        data.root_pos_w[0, 1] -= 3
        drift.update(data, False)
        data.root_pos_w.zero_()
        drift.update(data, True)
        drift.update(data, False)
        self.assertIn('yaw_change=+2.00deg', drift.summary(.02))
        self.assertEqual(drift.steps, 1)
        self.assertEqual(drift.max_y.item(), 3)
