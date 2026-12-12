import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from supermimic.learners.policy_learner import gae_returns
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.replay_buffer import ReplayBuffer
from tensordict import TensorDict

from superdex.hand import HandCube, WarpHandCube
from superdex.learn import (PRESETS, Collector, Config, Imagination, apply_overrides, make_dynamics,
                            make_representation, make_task, replay_schema, train, world_batches,
                            world_learner_cfg)
from superdex.tasks import check_reward, yaw_delta


def smoke():
    return apply_overrides(Config(), PRESETS["smoke"])


class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.compiler.set_stance("force_eager")
        torch.manual_seed(1)
        self.cfg = smoke()
        self.env = HandCube(8, self.cfg.hand)
        self.addCleanup(self.env.close)
        self.rep = make_representation(self.env, self.cfg)
        self.task = make_task(self.cfg, self.env)

    def test_physics(self):
        env = self.env
        check_reward(self.task, env.rest_state)
        s = env.reset()
        self.assertEqual(env.dt, .02)
        self.assertGreater(s.unique(dim=0).shape[0], 1)
        neg = s.clone()
        neg[:, 3:7] *= -1
        r = self.rep.represent(s)
        torch.testing.assert_close(r, self.rep.represent(neg))
        torch.testing.assert_close(s, self.rep.reconstruct_full_state(self.rep.extract_aux_state(s), r))
        high = torch.full((8,16), 10.)
        np.testing.assert_allclose(env.targets(high), env.targets(self.task.bound_action(high)), atol=1e-6)
        peak = 0
        for _ in range(40):
            nxt = env.step(torch.randn(8, 16)*.5)
            peak = max(peak, float(yaw_delta(s[:, 3:7], nxt[:, 3:7]).abs().max()))
        self.assertGreater(peak, .05)
        dropped = nxt.clone()
        dropped[:, 2] -= 1
        a = high*0
        reward, done = self.task.reward(s, dropped, a, a, self.task.eval_goals(8), imagined=False)
        self.assertTrue(done.all() and (reward < 0).all())

    def test_slew(self):
        self.task.cfg.max_action_change = .25
        prev = torch.zeros(8, 16)
        action = torch.full_like(prev, 3.)
        model = make_dynamics(self.cfg, self.env, self.rep)
        sim = Imagination(model, self.rep, self.task, False)
        sim.reset(dict(state=self.env.reset(), prev_action=prev, goal=self.task.eval_goals(8)))
        sim.step(action)
        torch.testing.assert_close(sim.prev_action, self.task.command(action, prev))
        self.assertTrue((sim.prev_action.abs() <= .25).all())

    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg = smoke()
            cfg.iterations = 1
            train(cfg, Path(tmp)/"base")
            cfg.world_init = str(Path(tmp)/"base/best.pt")
            cfg.pretrain_world = 0
            cfg.world.updates_per_iter = 0
            train(cfg, Path(tmp)/"frozen")
            cfg.world.updates_per_iter = 1
            train(cfg, Path(tmp)/"fine")
            def model(name):
                return torch.load(Path(tmp)/name/"best.pt", weights_only=True)["dynamics"]
            base, frozen, fine = map(model, ("base","frozen","fine"))
            torch.testing.assert_close(base, frozen, atol=0,rtol=0)
            self.assertTrue(any(not torch.equal(base[k],fine[k]) for k in base if "weight" in k))

    def test_wrap(self):
        buf = ReplayBuffer(replay_schema(), 6, 1)
        for t in range(9):
            d = {k: torch.zeros_like(v[:, 0]) for k,v in buf._storage.items()}
            d["state"].fill_(t)
            d["action"].fill_(t)
            d["next_state"].fill_(t+100)
            d["terminated"].fill_(t==4)
            d["truncated"].fill_(t==6)
            buf.insert(TensorDict(d, [1]))
        w = next(world_batches(buf, 2, 128, 1, "cpu"))
        a = w["action"][:, :2, 0]
        self.assertEqual(set(a[:, 0].tolist()), {3,5,7})
        torch.testing.assert_close(a[:, 1], a[:, 0]+1)
        torch.testing.assert_close(w["state"][:, 1:, 0], a+100)

    def test_fit_and_bptt(self):
        c, e, rep = self.cfg, self.env, self.rep
        buf = ReplayBuffer(replay_schema(), 24, 8)
        s, a, _, _ = Collector(e,self.task,rep,c,torch.Generator()).collect(20,buf,noise_std=.5)
        model = make_dynamics(c,e,rep)
        learner = WorldModelLearner(model,rep,world_learner_cfg(c.world,1),device="cpu")
        learner.update_normalization(s,a)
        batch = next(world_batches(buf,4,16,1,"cpu"))
        loss = [float(learner.update([batch])["Loss/state"]) for _ in range(400)]
        print("overfit",loss[0],loss[-1])
        self.assertLess(loss[-1], loss[0]*.4)
        model.requires_grad_(False)
        sim = Imagination(model,rep,self.task,False)
        sim.reset(buf._storage[:, 0])
        first = a[0].clone().requires_grad_()
        sim.step(first)
        _,reward,_ = sim.step(a[1])
        # Third reward has no direct first-action smoothness penalty.
        _,reward,_ = sim.step(a[2])
        grad, = torch.autograd.grad(reward.sum(), first)
        self.assertTrue(torch.isfinite(grad).all() and grad.norm()>0)

    def test_gae(self):
        r = torch.ones(2,1,1)
        v = torch.zeros_like(r)
        d = torch.tensor([0.,1.]).view_as(r)
        y = gae_returns(v,torch.full((1,1),99.),r,d,.9,1.)
        torch.testing.assert_close(y.flatten(),torch.tensor([1.9,1.]))

    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            def run(name, it, resume=None):
                cfg = smoke()
                cfg.iterations = it
                out = Path(tmp)/name
                train(cfg,out,resume)
                return torch.load(out/"checkpoint.pt", weights_only=True)
            short = run("partial", 2)
            long = run("full", 4)
            resumed = run("resumed", 4, short)
            for k in ("actor","critic","dynamics"):
                torch.testing.assert_close(long[k],resumed[k],rtol=0,atol=0)
                self.assertTrue(any(not torch.equal(v,short[k][key]) for key,v in long[k].items()
                                    if "weight" in key))
            torch.testing.assert_close(long["restart"]["replay"],resumed["restart"]["replay"],rtol=0,atol=0)
            lines = [json.loads(x) for x in (Path(tmp)/"full/metrics.jsonl").read_text().splitlines()]
            for key in ("Policy/grad_norm","Policy/critic_grad_norm_clipped"):
                self.assertGreater(lines[-2][key],0)

    @unittest.skipUnless(os.getenv("CHECK_WARP"), "opt-in Warp CPU compilation")
    def test_warp(self):
        e = WarpHandCube(8,self.cfg.hand,device="cpu")
        self.addCleanup(e.close)
        cpu = HandCube(16,self.cfg.hand)
        self.addCleanup(cpu.close)
        torch.testing.assert_close(e.reset(),cpu.reset()[:8],atol=2e-6,rtol=2e-6)
        snap = e.get_physics()
        a = torch.randn(16,16)*.1
        truth = cpu.step(a)[:8]
        actual = e.step(a[:8])
        self.assertLess((actual[:,:3]-truth[:,:3]).norm(dim=-1).max(), .002)
        e.set_physics(snap)
        torch.testing.assert_close(e.step(a[:8]),actual,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(e.reset(torch.tensor([1]))[2:],actual[2:])


if __name__ == "__main__":
    unittest.main()
