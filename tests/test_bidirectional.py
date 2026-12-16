import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/rsl_rl"))
try:
    import eval_bidirectional as bi
    try:
        import mujoco
    except ImportError:
        mujoco = None
    if mujoco:
        import torch
        import eval_counterfactual as cf
finally:
    sys.path.pop(0)


class Bidirectional(unittest.TestCase):
    def test_contrasts(self):
        values = {g: 100 - x - y / 2 for g, (x, y) in bi.GROUPS.items()}
        delta = bi.contrasts(values)
        self.assertEqual(delta["entry30"], 30)
        self.assertEqual(delta["restore30"], 15)
        self.assertEqual(delta["entry15_given50"], 15)
        self.assertEqual(delta["restore15_given50"], 7.5)
        self.assertEqual(delta["both50"], 75)

    @unittest.skipUnless(mujoco, "Requires MuJoCo")
    def test_direction_and_reset(self):
        prop = torch.ones(1, 480)
        prev = torch.zeros(1, 29)
        token = torch.ones(1, 32)
        ctrl = SimpleNamespace(blind=lambda p: prev,
                               heads=SimpleNamespace(adapter=lambda x: x[:, -1:]))
        class Actor:
            def __call__(self, p, d):
                return prev

            def norm(self, p):
                return p

        ctrl.student = Actor()

        def sample(j, window):
            action, beta, visual = cf.forced(ctrl, prop, None, prev, token, j, 15, window)
            return action[0, 0].item(), beta, visual

        self.assertEqual(sample(0, (30, 0)), (-1., 1., False))
        self.assertEqual(sample(15, (30, 0)), (0., 0., True))
        self.assertEqual(sample(0, (0, 50)), (0., 0., False))
        self.assertEqual(sample(15, (0, 50)), (1., 1., True))
        self.assertEqual(sample(40, (0, 50)), (.5, .5, True))
        for j in range(70):
            for w in (0, 30, 50):
                self.assertEqual(sample(j, (w, w)), sample(j, w))
