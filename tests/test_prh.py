"""CPU checks with randomly initialized actors. No trained weights required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
from bilnd_depth_lab.models import mlp, DepthStudent
from bilnd_depth_lab.prh import Controller, Heads, Faults, train, load_pair
from bilnd_depth_lab.deployment import SDK, ISAAC_TO_SDK


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        self.p = torch.randn(2, 480)
        self.d = torch.rand(2, 7296)
        self.ctrl = Controller(mlp(480), DepthStudent(), Heads())

    def test_inference_hysteresis_and_reset(self):
        c = self.ctrl
        def tick(score):
            layer = c.heads.quality[-1]
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.fill_(torch.logit(torch.tensor(score)).item())
                return c.step(self.p, self.d)
        a, info = tick(.9)
        torch.testing.assert_close(a, c.student(self.p, self.d))
        self.assertTrue(tick(.6)[1]["visual"].all())
        c.reset(torch.tensor([0, 1]))
        _, info = tick(.2)
        self.assertEqual(info["beta"].flatten().tolist(), [1., 0.])
        self.assertTrue(c.token[0].abs().sum() > 0)
        self.assertFalse(c.token[1].any())
        for _ in range(15):
            a, info = tick(.6)
        torch.testing.assert_close(a, c.blind(self.p))
        self.assertFalse(c.token.any())
        self.assertTrue(tick(.9)[1]["switched"].all())

    def test_stale_token_expires_inside_hysteresis_band(self):
        c = self.ctrl
        quality = torch.ones(2, 1, 5, 8)
        with torch.no_grad():
            c.step(self.p, self.d, supervision=quality)
            c.token.fill_(1)
            for _ in range(16):
                c.step(self.p, self.d, supervision=quality * .6)
            self.assertTrue(c.visual.all())
            self.assertFalse(c.token.any())

    def test_history_and_faults(self):
        f = Faults(1, "cpu")
        reset = torch.tensor([True, True])
        clean = torch.ones_like(self.d)
        a, _ = f.apply(clean, torch.tensor([0, 0]), reset)
        b, q = f.apply(clean, torch.tensor([5, 2]), ~reset)
        self.assertTrue(torch.equal(a[:, 2432:], b[:, :4864]))
        self.assertEqual(q[0].sum(), 0)
        self.assertAlmostEqual(q[1].mean().item(), .25)
        c, _ = f.apply(clean*.3, torch.tensor([4, 4]), torch.tensor([False, True]))
        self.assertFalse(c[0, -2432:].any())
        self.assertTrue((c[1] == .3).all())

    def test_adapter_gradient(self):
        self.ctrl.step(self.p, self.d, supervision=torch.ones(2, 1, 5, 8))
        _, info = self.ctrl.step(self.p, self.d, supervision=torch.zeros(2, 1, 5, 8))
        info["loss"].backward()
        for part in (self.ctrl.heads.quality, self.ctrl.heads.adapter):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in part.parameters()), 0)
        for actor in (self.ctrl.blind, self.ctrl.student):
            self.assertTrue(all(p.grad is None for p in actor.parameters()))

    def test_training_round_trip(self):
        with TemporaryDirectory() as tmp:
            smoke(Path(tmp))


def smoke(folder):
    names = [SDK[i] for i in ISAAC_TO_SDK]
    args = SimpleNamespace(seed=7, max_iterations=1, blind=folder/"blind.pt", student=folder/"student.pt")
    torch.save({"model_state_dict": {"actor."+k: v for k, v in mlp(480).state_dict().items()}}, args.blind)
    torch.save(dict(student=DepthStudent().state_dict(), joints=names), args.student)
    def observe():
        return torch.rand(8, 480), {"observations": {"depth": torch.rand(8, 7296)}}
    def step(action):
        assert action.shape == (8, 29) and torch.isfinite(action).all()
        p, info = observe()
        return p, None, torch.arange(8) == 2, info
    env = SimpleNamespace(device="cpu", get_observations=observe, step=step,
                          unwrapped=SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=names)}))
    train(env, args, folder)
    load_pair(args.blind, args.student, "cpu", checkpoint=folder/"prh_1.pt")
