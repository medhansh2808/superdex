"""Physical regressions for the multi-object branch, independent of CUDA."""

import json
import math
import os
import unittest
from types import SimpleNamespace

import torch

from superdex.hybrid.dynamics import Dynamics, features, fit
from superdex.hybrid.motions import collect, generate
from superdex.hybrid.multipolicy import Policy, make_actor
from superdex.hybrid.objects import ROOT, properties
from superdex.hybrid.replay import Replay
from superdex.hybrid.simulator import Simulator
from superdex.hybrid.skills import TASKS, increment, metrics, score


def settings():
    cfg = SimpleNamespace(**json.loads((ROOT / "multitask.json").read_text()))
    cfg.device = "cpu"
    cfg.num_envs = 4
    cfg.batch = 8
    cfg.search = 1
    return cfg


class Objects(unittest.TestCase):
    def test_distinct_physics_and_reset(self):
        contexts = []
        for task, name in TASKS.items():
            with self.subTest(task=task):
                env = Simulator(name, task == "cube_flip", 4, "cpu")
                s, c, u, ok = env.reset(42, True)
                self.assertTrue(ok.any())
                self.assertEqual(s.shape, (4, 53))
                self.assertAlmostEqual(
                    env.model.body("item").mass.item(), properties(name)["mass"]
                )
                contexts.append(env.context)
                world = env.data[0]
                for j, key in enumerate(("if_tip", "mf_tip", "rf_tip", "th_tip")):
                    import mujoco

                    mujoco.mj_forward(env.model, world)
                    v = world.geom(key).xpos - world.body("item").xpos
                    expected = torch.tensor(
                        world.body("item").xmat.reshape(3, 3).T @ v, dtype=torch.float32
                    )
                    torch.testing.assert_close(
                        env.relative(s)[0, j], expected, atol=1e-5, rtol=1e-5
                    )
                if not env.mobile:
                    self.assertEqual(
                        float(env.bound(u + 5, u, u)[:, 16:].abs().sum()), 0.0
                    )
                neg = s.clone()
                neg[:, 3:7] *= -1
                torch.testing.assert_close(features(env, s, c), features(env, neg, c))
                torch.testing.assert_close(
                    increment(s, neg), torch.zeros(4, 3), atol=1e-6, rtol=0
                )
        self.assertEqual(len(torch.stack(contexts).unique(dim=0)), 5)

    def test_measured_air_and_catch(self):
        cfg = settings()
        env = Simulator("cube", True, 4, "cpu")
        ref = generate(env, "cube_flip", cfg, lambda *a, **kw: None)
        self.assertTrue(ref["success"])
        demo = ref["demonstrations"]
        self.assertGreaterEqual(float(demo["progress"][0]), math.tau)
        self.assertGreaterEqual(float(demo["hold"][0]), 0.299)
        self.assertFalse(
            score("cube_flip", demo | {"touch": torch.ones_like(demo["touch"])})[
                "success"
            ].any()
        )
        c = demo["c"].clone()
        c[:, -1] = 0
        self.assertFalse(score("cube_flip", demo | {"c": c})["success"].any())
        self.assertLessEqual(
            float(demo["a"][..., 16:].diff(dim=1).abs().sub(env.v).max()), 1e-6
        )

    def test_fixed_palm_references_and_feedback(self):
        cfg = settings()
        for task, name in TASKS.items():
            with self.subTest(task=task):
                env = Simulator(name, False, 4, "cpu")
                ref = generate(env, task, cfg, lambda *a, **kw: None)
                self.assertTrue(ref["success"])
                self.assertEqual(env.model.nu, 16)
                p = Policy(task, env, cfg, make_actor([task], cfg), Dynamics(128), ref)
                torch.nn.init.constant_(p.actor.decoder[-1].bias, 0.1)
                # Even a biased decoder must preserve the calibrated motion.
                ep = collect(env, task, cfg.steps, 42, policy=p, nominal=True)
                i = ref["grasp"]
                self.assertTrue(ep["success"][i])
                self.assertEqual(float(ep["a"][..., 16:].abs().max()), 0)
                self.assertEqual(float(ep["s"][..., 45:].abs().max()), 0)
                if task != "cube_flip":
                    continue
                self.assertFalse(ep["palm"][i].any())
                self.assertTrue((ep["min_tips"][i, -15:] >= 2).all())
                for key, bad in (
                    ("palm", torch.ones_like(ep["palm"])),
                    ("min_tips", torch.ones_like(ep["min_tips"])),
                    ("touch", torch.ones_like(ep["touch"])),
                ):
                    self.assertFalse(
                        score(task, ep | {key: bad}, finger_only=True)["success"].any()
                    )
                base = ep["base"]
                raw = torch.ones_like(base)
                phase = torch.zeros(len(base), dtype=torch.long)
                s = ep["s"][:, 0].clone()
                nominal = p.combine(raw, base, base, base, phase, s)
                s[:, 0] += 0.01
                perturbed = p.combine(raw, base, base, base, phase, s)
                self.assertGreater(float((perturbed - nominal).abs().max()), 0.01)

    def test_nonfinite_world_does_not_poison_collection(self):
        env = Simulator("pen", False, 4, "cpu")
        native_step = env.step
        step = 0

        def inject(action):
            nonlocal step
            step += 1
            self.assertTrue(torch.isfinite(action).all())
            state, contact, touch = native_step(action)
            if step >= 2:
                state[0, 0] = torch.nan
            return state, contact, touch

        commands = torch.zeros(1, 8, 20)
        baseline = collect(env, "pen_spin", 8, 42, commands=commands, nominal=True)
        env.step = inject
        ep = collect(env, "pen_spin", 8, 42, commands=commands, nominal=True)
        self.assertTrue(ep["stable"][0])
        self.assertEqual(metrics(ep)["numerical_failures"], 1)
        self.assertEqual(ep["valid"][0].sum().item(), 1)
        self.assertFalse(ep["success"][0])
        self.assertFalse(ep["drop"][0])
        for key in ("s", "c", "a", "valid", "reward"):
            self.assertTrue(torch.isfinite(ep[key]).all(), key)
            torch.testing.assert_close(ep[key][1:], baseline[key][1:])
        replay = Replay(2)
        replay.add(ep)
        self.assertTrue(torch.isfinite(replay.draw(0, 64, 4)["target_s"]).all())

    def test_terminal_sampling_and_learning(self):
        torch.manual_seed(42)
        cfg = settings()
        task = "ball_balance"
        env = Simulator("ball", False, 4, "cpu")
        ref = generate(env, task, cfg, lambda *a, **kw: None)
        ep = collect(
            env, task, cfg.steps, 44, commands=ref["delta"][None], explore=True
        )
        b = Replay(2)
        b.add(ep)
        short = {k: v.clone() for k, v in ep.items()}
        short["valid"][:] = False
        short["valid"][0, 0] = True
        short["done"][0, 0] = True
        for _ in range(3):
            b.add(short)
        self.assertIs(b.blocks[0], ep)
        end = b.draw(1, 8, 4)
        self.assertEqual(int(end["target_valid"].sum()), 8)
        torch.testing.assert_close(end["target_s"][:, 0], ep["s"][0, 1].expand(8, -1))
        model = Dynamics(128)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        batch = b.draw(0, 8, 4)
        losses = [fit(model, opt, env, batch)["wm_loss"] for _ in range(25)]
        self.assertLess(float(losses[-1]), float(losses[0]))
        actor = make_actor(cfg.tasks, cfg)
        p = Policy(task, env, cfg, actor, model, ref)
        start = b.draw(0, 8, 4, True)
        obs = p.reset(start)
        raw = actor(obs)
        self.assertEqual(float(raw.detach().abs().max()), 0.0)
        p.step(raw)
        grad = torch.autograd.grad(p.s[:, :3].sum(), raw)[0]
        self.assertGreater(float(grad.norm()), 0.0)
        old = [next(net.parameters()).detach().clone() for net in (model, p.critic)]
        stats = p.learner.update([start])
        self.assertTrue(all(torch.isfinite(v) for v in stats.values()))
        torch.testing.assert_close(next(model.parameters()), old[0])
        self.assertFalse(torch.equal(next(p.critic.parameters()), old[1]))
        self.assertGreater(float(actor.decoder[-1].weight.detach().norm()), 0.0)
        self.assertGreater(float(stats["Policy/grad_norm"]), 0.0)

    @unittest.skipUnless(os.getenv("CHECK_WARP"), "opt-in Warp contact path on CPU")
    def test_warp_objects(self):
        for task, name in TASKS.items():
            with self.subTest(task=task):
                env = Simulator(name, task == "cube_flip", 4, "cpu", warp_cpu=True)
                s, c, u, valid = env.reset(42, True)
                self.assertTrue(valid.any(), name)
                n, new, touched = env.step(u)
                self.assertTrue(torch.isfinite(n).all())
                self.assertTrue(torch.all(touched >= new))
                self.assertLess(
                    float((s[valid, :3] - n[valid, :3]).norm(dim=-1).median()), 0.01
                )
                self.assertTrue(c[valid].any(-1).all())
                if task == "cube_flip":
                    ref = generate(env, task, settings(), lambda *a, **kw: None)
                    self.assertTrue(ref["success"])
                if name == "screwdriver":
                    # Seed 42 hit a nonfinite cylinder contact on step 28.
                    generate(env, task, settings(), lambda *a, **kw: None)
                    # A single invalid tool reset used to poison all action gradients.
                    state, _, _, accepted = env.reset(3000042)
                    self.assertTrue(torch.isfinite(state).all())
                    self.assertTrue(accepted.any())
                    self.assertTrue(torch.isfinite(env.q).all())
