import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
import torch
from bilnd_depth_lab.models import mlp, DepthStudent
from bilnd_depth_lab.deployment import ISAAC_TO_SDK, SDK
from bilnd_depth_lab.prh import train, load_pair
from bilnd_depth_lab.prh_v3 import ControllerV3, HeadsV3, FutureLabels, MODES_V3


def smoke(path, **options):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    names = [SDK[i] for i in ISAAC_TO_SDK]
    args = SimpleNamespace(seed=7, prh_version="v3", max_iterations=5, action_scale=10.,
                           blind=path/"blind.pt", student=path/"student.pt", risk_horizon=25, **options)
    torch.save({"model_state_dict": {"actor."+k: v for k, v in mlp(480).state_dict().items()}}, args.blind)
    torch.save(dict(student=DepthStudent().state_dict(), joints=names), args.student)
    def observe():
        return torch.rand(8, 480), {"observations": {"depth": torch.rand(8, 7296)}, "time_outs": torch.zeros(8)}
    def step(action):
        assert action.shape == (8, 29) and torch.isfinite(action).all()
        p, info = observe()
        return p, None, torch.arange(8) == 2, info
    robot = SimpleNamespace(joint_names=names, data=SimpleNamespace(heading_w=torch.zeros(8),
        root_lin_vel_w=torch.rand(8, 3), root_ang_vel_w=torch.rand(8, 3), projected_gravity_b=torch.rand(8, 3)))
    env = SimpleNamespace(device="cpu", get_observations=observe, step=step, unwrapped=SimpleNamespace(
        scene={"robot": robot}, command_manager=SimpleNamespace(get_command=lambda _: torch.zeros(8, 3))))
    train(env, args, path)
    return load_pair(args.blind, args.student, "cpu", checkpoint=path/"prh_5.pt")[0]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.c = ControllerV3(mlp(480), DepthStudent(), HeadsV3())
        self.p = torch.rand(2, 480)
        self.d = torch.rand(2, 2432).repeat(1, 3)
        with torch.no_grad():
            layer = self.c.heads.quality[-1]
            layer.weight.zero_()
            layer.bias.fill_(4)

    def tick(self, good, **kwargs):
        with torch.no_grad():
            layer = self.c.heads.future[-1]
            layer.weight.zero_()
            layer.bias.fill_(5 if good else -5)
        return self.c.step(self.p, self.d, **kwargs)

    def test_terminal_and_fault_boundary(self):
        q = FutureLabels(3, 1.)
        ctx = torch.ones(3, 2)
        z = torch.zeros(3, dtype=torch.bool)
        self.assertIsNone(q.push(ctx, z.float(), z.long(), ~z & torch.tensor([1,1,0]).bool(),
                                 torch.tensor([1,0,0]).bool()))
        ctx.zero_()
        q.push(ctx, z.float()+100, z.long()+1, z, z)
        state, target = q.push(ctx, z.float()+100, z.long(), z, z)
        self.assertTrue((state == 1).all())
        torch.testing.assert_close(target.flatten(), torch.exp(torch.tensor([-4., 0., 0.])))

    def test_future_uses_later_cost(self):
        q = FutureLabels(2, .5)
        z = torch.zeros(1, dtype=torch.bool)
        q.push(self.p[:1], z.float(), z.long(), z, z)
        _, target = q.push(self.p[:1], z.float()+3, z.long(), z, z)
        torch.testing.assert_close(target, torch.exp(-torch.ones(1, 1)))

    def test_recovery_and_reset(self):
        self.tick(True)
        self.assertTrue((self.tick(False)[1]["beta"] == 1).all())
        self.assertTrue((self.tick(True)[1]["beta"] == 1).all())
        self.c.reset(torch.tensor([True, False]))
        _, out = self.tick(False)
        self.assertEqual(out["beta"].flatten().tolist(), [0., 1.])
        self.assertEqual(out["repeated"].flatten().tolist(), [0., 3.])
        self.assertFalse(self.c.cache[0].any())
        for _ in range(15):
            a, out = self.tick(False)
        self.assertFalse(self.c.cache.any())
        torch.testing.assert_close(a, self.c.blind(self.p))
        self.c.mode = "one_way"
        a, out = self.tick(True)
        self.assertFalse(out["beta"].any())
        torch.testing.assert_close(a, self.c.student(self.p, self.d))

    def test_interactive_window(self):
        self.c.handover_steps = 30
        self.c.mode = "one_way"
        self.tick(True)
        for i in range(16):
            _, out = self.tick(False)
            self.assertAlmostEqual(out["beta"][0].item(), 1 - i/30, places=6)
        self.assertFalse(self.c.cache.any())
        _, out = self.tick(True)
        self.assertFalse(out["beta"].any())

    def test_handover_gradient(self):
        self.tick(True)
        _, out = self.tick(False, supervision=torch.ones(2, 1, 5, 8), reference=torch.rand(2, 29))
        out["loss"].backward()
        for layer in [self.c.heads.selector, self.c.heads.project, self.c.heads.adapter[0]]:
            self.assertGreater(layer.weight.grad.abs().sum(), 0.)
        for actor in [self.c.blind, self.c.student]:
            self.assertTrue(all(p.grad is None for p in actor.parameters()))

    def test_all_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = smoke(Path(tmp))
            self.assertEqual(c.horizon, 25)
            for mode in MODES_V3:
                c.reset()
                c.mode = mode
                action, out = c.step(self.p, self.d)
                self.assertTrue(torch.isfinite(action).all())
                if mode == "no_future":
                    torch.testing.assert_close(out["predicted"], out["score"])
            c = smoke(Path(tmp), no_future=True, no_spatial=True, no_temporal=True, one_way=True)
            self.assertEqual(len(c.disabled), 4)
