"""Optional four-axis servo mount. SI units, rotation about the palm cradle."""

import mujoco as mj

PIVOT = (-0.046, 0.033, 0.158)
LIMITS = (0.08, 0.08, 0.18, 0.85)
VELOCITY = (1.0, 1.0, 3.0, 26.0)
ACCEL = (30.0, 30.0, 120.0, 1200.0)


def attach(spec):
    palm = spec.body("palm")
    for i, (name, axis) in enumerate(
        zip(
            ("slide_x", "slide_y", "lift", "pitch"),
            [(1, 0, 0), (0, -1, 0), (0, 0, -1), (0, -1, 0)],
            strict=True,
        )
    ):
        angular = i == 3
        bound = LIMITS[i]
        limits = [-bound, bound]
        palm.add_joint(
            name=name,
            type=mj.mjtJoint.mjJNT_HINGE if angular else mj.mjtJoint.mjJNT_SLIDE,
            axis=axis,
            pos=(-0.046, -0.033, -0.058) if angular else (0, 0, 0),
            limited=True,
            range=limits,
            damping=0.02 if angular else 2.0,
        )
        actuator = spec.add_actuator(
            name=name + "_act", target=name, trntype=mj.mjtTrn.mjTRN_JOINT
        )
        kp, kd, effort = (115, 1.2, 9) if angular else (6500, 115, 130)
        actuator.gainprm[0] = kp
        actuator.biastype = mj.mjtBias.mjBIAS_AFFINE
        actuator.biasprm[:3] = [0, -kp, -kd]
        actuator.ctrllimited = actuator.forcelimited = True
        actuator.ctrlrange = limits
        actuator.forcerange = [-effort, effort]
