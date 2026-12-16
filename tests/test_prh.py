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


def smoke(folder, version="v1"):
    names = [SDK[i] for i in ISAAC_TO_SDK]
    args = SimpleNamespace(seed=7, prh_version=version, max_iterations=1 if version == "v1" else 2, blind=folder/"blind.pt", student=folder/"student.pt")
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
    return load_pair(args.blind, args.student, "cpu", checkpoint=folder/f"prh_{args.max_iterations}.pt")[0]


class V2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)

    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            c = smoke(Path(tmp), "v2")
            self.assertEqual(c.version, "v2")
            self.assertEqual(c.scale, 10.)
            with self.assertRaises(ValueError):
                load_pair(Path(tmp)/"blind.pt", Path(tmp)/"student.pt", "cpu",
                          checkpoint=Path(tmp)/"prh_2.pt", mode="unrecognized")

    def test_selective_faults_and_reset(self):
        from bilnd_depth_lab.prh_v2 import Bursts
        f = Bursts(7, "cpu")
        x = torch.full((6, 7296), .5)
        x[:, -1] = 1.
        kind = torch.arange(6)
        params = torch.tensor([[1., .3, .25, .5]]).repeat(6, 1)
        f.apply(x, kind*0, torch.ones(6), params)
        y, label = f.apply(x*.8, kind, torch.zeros(6), params, valid=x[:, -2432:] < 1.)
        z = y[:, -2432:]
        torch.testing.assert_close(z[0], x[0, -2432:]*.8)
        self.assertFalse(z[1, :-1].any())
        self.assertAlmostEqual(z[1, -1].item(), .8)
        self.assertAlmostEqual(label[2].mean().item(), .75)
        self.assertGreater(z[3].std(), .06)
        self.assertAlmostEqual(z[3, -1].item(), .8)
        torch.testing.assert_close(z[4], x[4, -2432:])
        self.assertFalse(z[5].any())
        after = f.apply(x*.8, kind, torch.ones(6), params)[0][4]
        torch.testing.assert_close(after, (x[4, -2432:] * .8).repeat(3))

    def test_schedule(self):
        from bilnd_depth_lab.prh_v2 import Bursts
        f = Bursts(42, "cpu")
        self.assertFalse(f.sample(torch.ones(100)).any())
        f.remaining.zero_()
        self.assertEqual(set(f.sample(torch.zeros(100)).tolist()), set(range(1, 6)))
        self.assertTrue(((f.remaining >= 4) & (f.remaining <= 149)).all())
        params = f.params.clone()
        f.sample(torch.zeros(100))
        torch.testing.assert_close(f.params, params)
        self.assertFalse(f.sample(torch.ones(100)).any())

    def test_gate_gradients_and_memory(self):
        from bilnd_depth_lab.prh_v2 import ControllerV2, HeadsV2, action_quality
        c = ControllerV2(mlp(480), DepthStudent(), HeadsV2())
        p, d = torch.randn(2, 480), torch.rand(2, 7296)
        with torch.no_grad():
            c.heads.quality[-1].bias.fill_(3)
            c.heads.risk[-1].weight.zero_()
            c.heads.risk[-1].bias.fill_(-4)
            ref = c.student(p, d)
            grid = c.student.cnn(d.reshape(-1, 3, 38, 64)).reshape(-1, 32, 5, 8)
            torch.testing.assert_close(c.step(p, d)[0], c.blind(p))
            c.mode = "pixel"
            torch.testing.assert_close(c.step(p, d)[0], ref)
            c.mode = "prh"
        c.reset()
        for shift in (0., 1.):
            _, out = c.step(p, d, supervision=torch.rand(2, 1, 5, 8), reference=ref+shift,
                            clean_grid=grid, teacher_gate=True)
            torch.testing.assert_close(out["target"], action_quality(ref+shift, ref, 10.))
            out["loss"].backward()
        self.assertTrue(out["switched"].all())
        for mod in (c.heads.quality, c.heads.risk, c.heads.selector, c.heads.adapter):
            self.assertGreater(sum(w.grad.abs().sum().item() for w in mod.parameters()), 0.)
        self.assertTrue(all(w.grad is None for net in (c.blind, c.student) for w in net.parameters()))
        c.reset(torch.tensor([0, 1]))
        self.assertFalse(c.token[1].any())
        for _ in range(15):
            act, info = c.step(p, d)
        torch.testing.assert_close(act, c.blind(p))
        self.assertFalse(c.token.any())
