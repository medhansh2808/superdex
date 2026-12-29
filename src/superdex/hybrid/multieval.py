"""Held-out physical replay diagnostics and measured-state video."""

import mujoco as mj
import numpy as np
import torch

from .skills import GOAL, increment, reward


@torch.no_grad()
def errors(p, ep):
    h = max(p.cfg.horizon, p.cfg.model_horizon)
    T = p.cfg.steps
    idx = torch.arange(0, T - h + 1, h, device=ep["s"].device)

    def read(key, j=0):
        return ep[key][:, idx + j].flatten(0, 1)

    s, c = read("s"), read("c")
    start = s
    x = ep["s"][:, 0].repeat_interleave(len(idx), 0)
    prev = torch.where(
        (idx == 0)[None, :, None], ep["base"][:, None], ep["a"][:, idx - 1]
    ).flatten(0, 1)
    total = read("progress_start")
    ret, real, survival = 0.0, 0.0, 1.0
    out = {}
    for j in range(h):
        a = read("a", j)
        n, logits = p.dynamics(p.env, s, c, a)
        c = logits.sigmoid()
        r, done, dp = reward(
            p.task,
            s,
            n,
            x,
            c,
            a,
            prev,
            (idx + j).repeat(len(ep["s"])) / T,
            total,
            GOAL[p.task],
            True,
            finger_only=p.env.finger_flip,
        )
        total = total + dp
        ret = ret + survival * r
        survival = survival * (1 - done)
        real = real + read("reward", j)
        s, prev = n, a
        if j + 1 in (1, 4, h):
            target = read("s", j + 1)
            valid = read("valid", j)

            def avg(v):
                return float((v * valid).sum() / valid.sum().clamp_min(1))

            out[str(j + 1)] = dict(
                n=int(valid.sum()),
                position_mm=avg((s[:, :3] - target[:, :3]).norm(dim=-1) * 1000),
                orientation_deg=avg(increment(s, target).norm(dim=-1).rad2deg()),
                stationary_deg=avg(increment(start, target).norm(dim=-1).rad2deg()),
                angular_rad_s=avg((s[:, 26:29] - target[:, 26:29]).norm(dim=-1)),
                contact_brier=avg((c - read("c", j + 1)).square().mean(-1)),
            )
    valid = read("valid")
    return dict(
        errors=out,
        imagined_short=avg(ret),
        physical_short=avg(real),
        return_mae=avg((ret - real).abs()),
    )


def gradient_probe(p, seed):
    """One bounded action perturbation per world, starting at identical resets."""
    env = p.env
    h = p.cfg.horizon
    s, c, base, ok = env.reset(seed)
    x = s
    prev = older = base
    residual = torch.zeros_like(base, requires_grad=True)
    ret = 0.0
    survival = 1.0
    total = torch.zeros_like(s[:, 0])
    for j in range(h):
        a = env.bound(base + p.delta[j] + (residual if not j else 0), prev, older)
        n, logits = p.dynamics(env, s, c, a)
        c = logits.sigmoid()
        r, d, dp = reward(
            p.task,
            s,
            n,
            x,
            c,
            a,
            prev,
            (torch.full_like(total, j / p.cfg.steps)),
            total,
            GOAL[p.task],
            True,
            finger_only=env.finger_flip,
        )
        ret = ret + r * survival
        total = total + dp
        survival = survival * (1 - d)
        s, older, prev = n, prev, a
    grad = torch.autograd.grad(ret[ok].sum(), residual)[0]
    if not torch.isfinite(grad).all() or grad.norm() == 0:
        raise FloatingPointError("No usable gradient through dynamics")
    direction = torch.nn.functional.normalize(grad, dim=-1) * p.scale * 0.1

    @torch.no_grad()
    def measured(sign):
        s, _, u, _ = env.reset(seed)
        x = s
        older = prev = u
        total = torch.zeros_like(s[:, 0])
        alive = ok
        result = 0.0
        for j in range(h):
            a = env.bound(
                u + p.delta[j] + (direction * sign if not j else 0), prev, older
            )
            n, c, _ = env.step(a)
            n = torch.where(alive[:, None], n, s)
            r, d, dp = reward(
                p.task,
                s,
                n,
                x,
                c,
                a,
                prev,
                torch.full_like(total, j / p.cfg.steps),
                total,
                GOAL[p.task],
                False,
                finger_only=env.finger_flip,
            )
            result = result + alive * r
            total = total + dp
            s, older, prev, alive = n, prev, a, alive & ~d.bool()
        return result

    diff = measured(1) - measured(-1)
    return dict(
        action_grad=float(grad.norm()),
        n=int(ok.sum()),
        physical_plus_minus=float(diff.sum() / ok.sum().clamp_min(1)),
        positive_fraction=float(((diff > 0) & ok).sum() / ok.sum().clamp_min(1)),
    )


def video(p, ep, out, log, prefix):
    import imageio_ffmpeg

    m = p.env.model
    m.vis.headlight.ambient[:] = 0.8
    m.vis.headlight.diffuse[:] = 0.8
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.04, 0.03, 0.25]
    cam.distance, cam.azimuth, cam.elevation = (
        (0.77 if p.env.mobile else 0.38),
        132,
        -24,
    )
    if not p.env.mobile:
        # Look along the axis of the requested turn where possible.
        cam.distance, cam.azimuth, cam.elevation, height = {
            "cube": (0.45, 149, -15, 0.221),
            "pen": (0.31, 111, -68, 0.227),
            "coin": (0.235, 187, -18, 0.23),
            "ball": (0.31, 91, -32, 0.218),
            "screwdriver": (0.36, 108, -58, 0.207),
        }[p.env.name]
        cam.lookat[2] = height
        m.vis.headlight.ambient[:] = 0.65
        m.vis.headlight.diffuse[:] = 0.55
        m.vis.headlight.specular[:] = 0.12
    try:
        with mj.Renderer(m, height=480, width=640) as renderer:
            for value, label in [(True, "success"), (False, "failure")]:
                ids = ((ep["success"] == value) & ep["stable"]).nonzero().flatten()
                if not len(ids):
                    continue
                k = int(ids[0])
                path = out / f"{prefix}-{p.task}-{label}-{k}.mp4"
                writer = imageio_ffmpeg.write_frames(
                    str(path), (640, 480), fps=50, codec="libx264"
                )
                writer.send(None)
                try:
                    for s in ep["s"][k, : int(ep["length"][k]) + 1].cpu().numpy():
                        if p.env.mobile:
                            d.qpos[:4] = s[45:49]
                        d.qpos[-23:-7], d.qpos[-7:] = s[7:23], s[:7]
                        mj.mj_forward(m, d)
                        renderer.update_scene(d, camera=cam)
                        # Visual-only orientation cues on symmetric objects.
                        if p.env.name in ("pen", "screwdriver", "coin"):
                            body = d.body("item")
                            radius = p.env.obj["radius"]
                            local = {
                                "pen": [0, 0, 0.065],
                                "coin": [0.010, 0, 0.002],
                                "screwdriver": [radius, 0, -0.024],
                            }[p.env.name]
                            scene = renderer.scene
                            mj.mjv_initGeom(
                                scene.geoms[scene.ngeom],
                                mj.mjtGeom.mjGEOM_SPHERE,
                                np.full(3, min(radius, 0.0035)),
                                body.xpos + body.xmat.reshape(3, 3) @ local,
                                np.eye(3).ravel(),
                                np.array([0.04, 0.12, 0.28, 1], np.float32),
                            )
                            scene.ngeom += 1
                        writer.send(np.ascontiguousarray(renderer.render()))
                finally:
                    writer.close()
                log("video", path=str(path))
    except Exception as exc:
        log("video_unavailable", reason=str(exc))


def controls(p, ep):
    a = ep["a"]
    env = p.env
    valid = ep["valid"][..., None]
    count = valid.sum().clamp_min(1) * env.model.nu
    saturated = ((a <= env.low + 1e-5) | (a >= env.high - 1e-5))[..., : env.model.nu]
    delta = a - (ep["base"][:, None] + p.delta).clamp(env.low, env.high)
    drift = (ep["s"][:, 1:, :3] - ep["s"][:, :1, :3]).norm(dim=-1)
    return dict(
        saturated_fraction=float((saturated & valid).sum() / count),
        correction_rms=float(((delta.square() * valid).sum() / count).sqrt()),
        displacement_mm=float(
            1000 * (drift * ep["valid"]).sum() / valid.sum().clamp_min(1)
        ),
    )


def gallery(calibration, heldout, destination):
    """Package measured MP4s and scores together for offline viewing."""
    import base64
    import json

    def load(folder):
        rows = (
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        )
        return {
            (r["task"], r["stage"]): r
            for r in rows
            if r["stage"] in ("script", "calibration", "test")
        }

    def clip(folder, task, result):
        path = next(folder.glob(f"policy-{task}-{result}-*.mp4"), None)
        if path is None:
            return "<p>No clip recorded</p>"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<video controls muted loop playsinline src="data:video/mp4;base64,{encoded}"></video>'

    def outcome(row):
        return "success" if row["success"] else "failure"

    def count(row, key="success"):
        n = row["valid_starts"]
        return f"{round(row[key] * n)}/{n}"

    fixed, test = load(calibration), load(heldout)
    cards = []
    for (task, stage), r in test.items():
        if stage != "test":
            continue
        nominal = fixed[task, "calibration"]
        script = test[task, "script"]
        cards.append(f"""
<section><h2>{task.replace("_", " ").title()}</h2>
<p>Held-out policy <b>{count(r)}</b> &nbsp; Script {count(script)}
 &nbsp; Policy drops {count(r, "drop")} &nbsp; Valid starts {r["valid_starts"]}/{r["attempts"]}</p>
<div><article>Calibrated start · {outcome(nominal)}{clip(calibration, task, outcome(nominal))}</article>
<article>Held-out success{clip(heldout, task, "success")}</article>
<article>Held-out failure{clip(heldout, task, "failure")}</article></div></section>""")
    html = (
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SuperDex / Native evaluation</title><style>
body{max-width:1280px;margin:2em auto;padding:0 3%;background:#10151c;color:#e8edf6;font:16px system-ui}
section{border-top:1px solid #384252;margin-top:2em}div{display:grid;gap:1em;grid-template-columns:repeat(3,1fr)}
article{color:#b5c8df}video{display:block;width:100%;margin-top:8px;border-radius:8px}b{color:#70dcb7}
button{color:inherit;background:#29384c;border:0;padding:.6em 1em;border-radius:6px;cursor:pointer}
@media(max-width:680px){div{grid-template-columns:1fr}}</style>
<h1>SuperDex / Native MuJoCo</h1>
<p>Calibrated starts replay the reference setup. Corrections can be zero.
Held-out scores use perturbed starts. Each available video shows the first valid trial with that outcome.</p>
<button onclick="play(.25)">Quarter speed</button> <button onclick="play(.5)">Half speed</button>
<button onclick="play(1)">Real time</button> <button onclick="for(const v of videos)v.pause()">Pause</button>
"""
        + "".join(cards)
        + """
<script>const videos=document.querySelectorAll("video");
function play(rate){for(const v of videos){v.playbackRate=rate;v.currentTime=0;v.play()}}</script>"""
    )
    destination.write_text(html, encoding="utf-8")


def plot(out, tasks):
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, key in zip(
        axes.flat, ["success", "drop", "simulator_return", "return_mae"], strict=True
    ):
        for t in tasks:
            seq = [r for r in rows if r["stage"] == "validation" and r["task"] == t]
            ax.plot([r["epoch"] for r in seq], [r[key] for r in seq], ".-", label=t)
        ax.set(xlabel="epoch", ylabel=key)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "progress.png")
    plt.close(fig)
