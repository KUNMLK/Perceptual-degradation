import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

import drive
from bilnd_depth_lab.raycaster import Camera
from bilnd_depth_lab.prh_v2 import Bursts


def press(d, keys):
    for k in keys:
        d.key(ord(k))
    return d.poll()


class Interactive(unittest.TestCase):
    def test_keys(self):
        d = drive.Drive()
        press(d, "1+2-3=0")
        self.assertEqual(d.strength, {1: 80, 2: 70, 3: 25})
        self.assertEqual(d.fault, 0)
        press(d, "g")
        self.assertEqual(d.fault, 3)
        press(d, "4-5+wwwww")
        self.assertEqual(d.command(), (.5, 0., 0.))
        self.assertEqual(d.fault, 5)
        d.switches = 2
        self.assertTrue(press(d, "r"))
        self.assertEqual(d.switches, 0)
        self.assertTrue(d.paused)
        press(d, "1" + "+" * 30)
        self.assertEqual(d.strength[1], 100)

    def test_matches_offline(self):
        d = drive.Drive()
        stream = drive.DepthStream()
        ref = Bursts(drive.SEED, "cpu")
        valid = np.ones((38, 64), bool)
        valid[:, :3] = False
        for i, k in enumerate("00123044500"):
            press(d, k)
            depth = np.where(valid, .2+i*.2, 3.)
            frame = Camera(None, None, None, valid, depth, depth, ~valid)
            obs = stream.apply(frame, d)
            clean = torch.tensor(depth/3, dtype=torch.float32).flatten().repeat(3)[None]
            expected, _ = ref.apply(clean, torch.tensor([int(k)]), torch.tensor([not i]),
                                    params=torch.tensor([[.75, .2, .75, .5]]), valid=torch.tensor(valid))
            torch.testing.assert_close(obs, expected, rtol=0, atol=0)
            last = obs.reshape(3, 38, 64)[-1]
            np.testing.assert_allclose(stream.last.depth, last.numpy()*3)
            if k == "4":
                torch.testing.assert_close(last, obs.reshape(3, 38, 64)[-2])
            if k == "5":
                self.assertFalse(last.any())

    @unittest.skipUnless(os.getenv("UNITREE_MUJOCO_DIR"), "Needs G1 scene")
    def test_view_and_pause_do_not_change_policy(self):
        from bilnd_depth_lab.sim2sim import Simulation, scene, ISAAC_TO_SDK
        model = scene(os.environ["UNITREE_MUJOCO_DIR"], "course", 5, 42)
        reference = []
        for role in ("student", "prh", "teacher", "blind"):
            with patch.object(drive, "ROLE", role), torch.inference_mode():
                sim = Simulation(model, ISAAC_TO_SDK)
                camera = drive.Perception(sim)
                d = drive.Drive()
                for i, key in enumerate("01234450"):
                    press(d, key)
                    if role != "student":
                        d.views.add("B")
                        camera.sample(d, False)
                    sim.observe("student" if role == "prh" else role, [.5, 0., 0.])
                    obs = camera.sample(d, True)
                    if role == "student":
                        reference.append(obs)
                    else:
                        self.assertEqual(camera.tile.shape, (178, 264, 3))
                        if role == "prh":
                            torch.testing.assert_close(obs, reference[i], rtol=0, atol=0)
                        else:
                            self.assertIsNone(obs)
                    sim.step(np.zeros(29))
