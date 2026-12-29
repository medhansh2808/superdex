"""Procedural single rigid bodies. Local z is the shaft axis."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from superdex.leap import leap_spec

from . import wrist

ROOT = Path(__file__).resolve().parents[3] / "configs"
SHAPES = ["box", "capsule", "cylinder", "sphere", "compound"]


def properties(name):
    return json.loads((ROOT / "objects" / f"{name}.json").read_text())


def build(obj, mobile):
    spec = leap_spec()
    if mobile:
        wrist.attach(spec)
    body = spec.worldbody.add_body(name="item", pos=[-0.045, 0.035, 0.2])
    body.add_freejoint(name="item_free")
    r, h = obj["radius"], obj["length"] / 2
    shape = obj["shape"]

    def geom(name, kind, size, z, mass, color):
        body.add_geom(
            name=name,
            type=getattr(mj.mjtGeom, "mjGEOM_" + kind.upper()),
            size=size,
            mass=mass,
            rgba=color,
            friction=obj["friction"],
            pos=[0, 0, z],
            solref=[0.004, 1.0],
        )

    if shape == "compound":
        geom("handle", "capsule", [r, h / 2 - r, 0], 0, obj["mass"] * 0.7, obj["color"])
        geom(
            "shaft",
            "capsule",
            [0.004, h / 2 - 0.004, 0],
            h,
            obj["mass"] * 0.3,
            [0.7, 0.74, 0.78, 1],
        )
    else:
        size = {
            "box": [r, r, h],
            "capsule": [r, h - r, 0],
            "cylinder": [r, h, 0],
            "sphere": [r, 0, 0],
        }[shape]
        geom("surface", shape, size, 0, obj["mass"], obj["color"])
    body.add_geom(
        name="marker",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[min(0.003, r * 0.3), 0, 0],
        pos=[r, 0, 0],
        mass=0.0,
        contype=0,
        conaffinity=0,
        rgba=[1, 0.96, 0.8, 1],
    )
    model = spec.compile()
    assert model.nu == 16 + 4 * mobile and model.nq == model.nu + 7
    return model


def context(model, obj, mobile):
    b = model.body("item")
    return np.array(
        [
            *map(float, (obj["shape"] == x for x in SHAPES)),
            obj["radius"] * 40,
            obj["length"] * 6,
            b.mass.item() * 15,
            *np.log1p(b.inertia * 1e6),
            *(b.ipos * 20),
            *(model.geom(int(b.geomadr[0])).friction * [1, 100, 1000]),
            float(mobile),
        ],
        np.float32,
    )
