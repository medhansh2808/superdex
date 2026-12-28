"""Small measured trajectories. Use CHECK_WARP=1 to also record a Warp control graph."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import torch

from superdex.checkpoint import atomic_save
from superdex.hand import TIP_GEOMS
from superdex.hybrid.control import Control, Episodes, Settings
from superdex.hybrid.reference import (
    generate,
    geometry,
    human_ik,
    inverse_targets,
    replay,
)
from superdex.hybrid.rollout import collect, model_errors
from superdex.hybrid.scene import Native, Tips, WarpControl, witness
from superdex.hybrid.train import load, restore, update, verify_bptt, weights
from superdex.manipulation import ACTION_SCALE, heading_step, orientation_error
from superdex.tasks import rotation_6d


class BackendSelection(unittest.TestCase):
    def test_cuda_policy_never_enters_capture_after_warmup(self):
        # Exercise CUDA routing without requiring hardware or invoking a CUDA kernel.
        c = Control.__new__(Control)
        c.cfg = Settings(device="cuda:0", variant="E", eager=False)
        c.actor = Mock()
        c.policy = SimpleNamespace(
            _captured_update=Mock(side_effect=AssertionError),
            _update_from=Mock(),
            _rollout_actor=Mock(),
        )
        capture = Mock()
        c.world = SimpleNamespace(_captured_update=capture, _update_from=Mock())
        c._configure_updates()
        for i in range(6):
            c.policy._captured_update(i)
        self.assertEqual(c.policy._update_from.call_count, 6)
        self.assertIs(c.policy._rollout_actor, c.actor)
        self.assertIs(c.world._captured_update, capture)
        c.cfg.eager = True
        c._configure_updates()
        self.assertIs(c.world._captured_update, c.world._update_from)


class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.compiler.set_stance("force_eager")
        torch.manual_seed(72)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.env = Native(4)
        cls.cfg = Settings(
            width=64, num_envs=4, model_batch=16, actor_batch=16, replay_rounds=2
        )
        cls.ref = generate(cls.cfg, cls.root, lambda *a, **kw: None)
        cls.control = Control(cls.env, cls.cfg, cls.ref)
        cls.ep, _ = collect(cls.control, cls.env, 71, train=True)

    def test_fk_values_and_backward(self):
        m = self.env.model
        q = self.ref["q"][::25].clone().requires_grad_()
        d = mujoco.MjData(m)
        points = []
        for row in q.detach().numpy():
            d.qpos[:16] = row
            mujoco.mj_forward(m, d)
            points.append([d.geom(k).xpos.copy() for k in TIP_GEOMS])
        actual = Tips(m)(q)
        torch.testing.assert_close(
            actual, torch.Tensor(np.array(points)), atol=2e-6, rtol=1e-6
        )
        slow = Tips(m, fast=False)(q)
        torch.testing.assert_close(actual, slow)
        gradients = [torch.autograd.grad(v.sum(), q)[0] for v in (actual, slow)]
        torch.testing.assert_close(*gradients)
        self.assertGreater(float(gradients[0].norm()), 0.0)

    def test_reference_selection_and_cache(self):
        info = self.ref
        results = info["results"]
        self.assertGreater(results[info["choice"]]["success"], 0)
        self.assertEqual(
            results[info["choice"]]["success"],
            max(x["success"] for x in results.values()),
        )
        log = []
        cache = generate(self.cfg, self.root, lambda stage, **kw: log.append(stage))
        self.assertEqual(log, ["reference_cache"])
        torch.testing.assert_close(cache["action"], info["action"])
        inv = inverse_targets(self.env, info["q"])
        self.assertTrue(torch.isfinite(inv).all())
        self.assertGreater((inv - info["q"]).abs().max(), 0.001)
        state, score = replay(self.env, info["action"][:, None].expand(-1, 4, -1))
        self.assertTrue(score.success().any())
        self.assertTrue((score.hold[score.success()] >= 50).all())
        self.assertTrue((state[-1, :3, 7:23] - state[0, :3, 7:23]).abs().max() > 0.05)

    def test_landmarks(self):
        q = self.ref["q"]
        tips = Tips(self.env.model)(q)
        solution = human_ik(
            self.env, tips.numpy(), self.ref["states"][1:, :7].numpy(), iterations=2
        )
        self.assertEqual(solution.shape, q.shape)
        self.assertTrue(solution.isfinite().all())

    def test_quaternion_and_progress(self):
        q = self.ref["states"][:, 3:7]
        torch.testing.assert_close(rotation_6d(q), rotation_6d(-q))
        self.assertLess(float(orientation_error(q, -q).max()), 1e-5)
        s = torch.zeros(401, 45)
        angle = torch.linspace(0, 4 * torch.pi, len(s))
        s[:, 3], s[:, 6] = (angle / 2).cos(), (angle / 2).sin()
        self.assertAlmostEqual(
            heading_step(s[:-1], s[1:]).sum().item(), 4 * np.pi, places=4
        )

    def test_replay_terminal_and_ring(self):
        buf = Episodes(self.cfg)
        ep = {k: v.clone() for k, v in self.ep.items()}
        ep["valid"].zero_()
        ep["valid"][0, :8] = True
        ep["drop"][0, 7] = True
        buf.add(ep)
        batch = buf.draw(8, 8)
        torch.testing.assert_close(batch["state"], ep["state"][0, :9].expand(8, -1, -1))
        torch.testing.assert_close(
            batch["action"][:, :8], ep["action"][0, :8].expand(8, -1, -1)
        )
        self.assertTrue((buf.draw(8, 8, True)["prev"] == 0).all())
        buf.add(self.ep)
        buf.add(ep)
        self.assertIs(buf.data[0], ep)
        self.assertIs(buf.data[1], ep)
        self.assertFalse((self.ep["drop"] & self.ep["truncated"]).any())

    def test_phase_and_command(self):
        c = Control(self.env, self.cfg, self.ref)
        t = torch.tensor([0, 50, 199, 200])
        raw = torch.zeros(4, 16)
        a = c.compose(raw, t)
        torch.testing.assert_close(a, c.commands[t.clamp(max=199)])
        self.env.reset()
        self.env.step(a)
        np.testing.assert_allclose(
            self.env.data[1].ctrl,
            (self.env.action_offset + ACTION_SCALE * a[1]).numpy(),
        )
        extremes = c.compose(torch.full_like(raw, 1000), t)
        torch.testing.assert_close(extremes, self.env.bound_action(extremes))
        cfg = Settings(task="continuous", width=64)
        self.assertEqual(
            Control(self.env, cfg, self.ref).index(t).tolist(), [0, 0, 49, 0]
        )
        s = self.ep["state"][:, 0]
        _, done = c.reward(s, s, a, a, t, t.float() + 1, True)
        self.assertTrue((done[2:] == 1).all())
        n = s.clone()
        n[:, 2] -= 0.07
        reward, done = c.reward(s, n, a, a, t, t.float() + 1, False)
        self.assertTrue((done == 1).all() and (reward < 0).all())

    def test_overfit_bptt_and_restore(self):
        c = Control(self.env, self.cfg, self.ref)
        buf = Episodes(self.cfg)
        buf.add(self.ep)
        valid = self.ep["valid"]
        c.world.update_normalization(
            self.ep["state"][:, :-1][valid], self.ep["action"][valid]
        )
        batch = buf.draw(8, 16)
        losses = [float(c.world.update([batch])["Loss/state"]) for _ in range(40)]
        print("Hybrid fixed-window loss", losses[0], losses[-1])
        self.assertLess(losses[-1], losses[0])
        c.actor.update_normalization(c.reset(buf.draw(4, 16, True)))
        self.assertGreater(verify_bptt(c, buf), 0)
        old = [p.detach().clone() for p in c.dynamics.parameters()]
        before = c.actor.decoder[-1].weight.detach().clone()
        stats = update(c, buf, 2, True)
        self.assertGreater(stats["Policy/grad_norm"], 0)
        self.assertGreater(stats["Policy/critic_grad_norm_clipped"], 0)
        self.assertFalse(torch.equal(c.actor.decoder[-1].weight, before))
        for a, b in zip(old, c.dynamics.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertIn("8", model_errors(c, self.ep)["errors"])
        path = self.root / "restart.pt"
        atomic_save(
            dict(
                **weights(c),
                reference=self.ref,
                episodes=buf.data,
                cursor=buf.cursor,
                optimizers=[o.state_dict() for o in c.optimizers],
                rng=torch.get_rng_state(),
                cuda=None,
            ),
            path,
        )
        c2 = Control(self.env, self.cfg, self.ref)
        buf2 = Episodes(self.cfg)
        restore(c2, buf2, load(path))
        original = update(c, buf, 1, True)
        restore(c2, buf2 := Episodes(self.cfg), load(path))
        restarted = update(c2, buf2, 1, True)
        self.assertAlmostEqual(
            original["actor_loss"], restarted["actor_loss"], places=6
        )
        torch.testing.assert_close(
            c.actor.decoder[-1].weight, c2.actor.decoder[-1].weight
        )
        self.assertEqual(geometry(c2.env), self.ref["meta"]["sim"])

    @unittest.skipUnless(
        os.getenv("CHECK_WARP"), "set CHECK_WARP=1 for Warp integration"
    )
    def test_interval_capture(self):
        env = WarpControl(4, "cpu", cube_mm=50, yaw_reward="quarter")

        def rollout():
            env.reset()
            return torch.stack([env.step(a.expand(4, -1)) for a in witness()[:40]])

        baseline = rollout()
        self.assertTrue(env.enable())
        torch.testing.assert_close(baseline, rollout(), atol=1e-6, rtol=1e-6)
