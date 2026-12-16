import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import mujoco as mj
except ImportError:
    mj = None


@unittest.skipUnless(mj, "Requires MuJoCo")
class Counterfactual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/rsl_rl"))
        try:
            import eval_counterfactual
            cls.cf = eval_counterfactual
        finally:
            sys.path.pop(0)

    def test_fork_isolation(self):
        m = mj.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
        d = mj.MjData(m)
        mj.mj_step(m, d)
        rays = SimpleNamespace(data=d, rng=np.random.default_rng(42))
        sim = SimpleNamespace(m=m, d=d, rays=rays, states=[[1]], frames=[[2]], last=np.zeros(29))
        b = self.cf.fork(sim)
        self.assertIs(b.rays.data, b.d)
        np.testing.assert_array_equal(b.d.qacc_warmstart, d.qacc_warmstart)
        self.assertEqual(b.rays.rng.random(), rays.rng.random())
        b.states[0][0] = b.frames[0][0] = b.last[0] = 3
        mj.mj_step(m, b.d)
        self.assertGreater(b.d.time, d.time)
        self.assertEqual((sim.states, sim.frames, sim.last[0]), ([[1]], [[2]], 0))

    def test_failure_only_charged_after_it_occurs(self):
        row = dict(status="running", speed_sq=0., turn_sq=0., tilt_sq=0., x=0., y=0., tilt_deg=0., jump=0.)
        trace = [row, dict(row, status="fall")]
        self.assertEqual(self.cf.score(trace, 1)["J"], 0.)
        self.assertEqual(self.cf.score(trace, 4)["J"], 1.5)
        self.assertEqual(self.cf.score([dict(row, status="finish")], 4)["J"], 0.)

    def test_token_pairing(self):
        row = dict(site="early", fault="freeze", horizon=25, window=5, jump_in=1., jump_at_restore="")
        rows = [dict(row, mode="zero", J=.4), dict(row, mode="token", J=.2, token_steps=5)]
        self.assertAlmostEqual(self.cf.handover_pairs(rows)[0]["token_gain"], .2)
        rows[1].update(token_steps=0, J=.4)
        self.assertEqual(self.cf.handover_pairs(rows)[0]["token_gain"], "")
