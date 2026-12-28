# SPDX-License-Identifier: Apache-2.0
"""A procedural wheeled quadruped for simulation. All dimensions are illustrative."""

import math

LIMBS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{side}_{part}_joint" for side in LIMBS for part in ("hip", "thigh", "calf"))
JOINTS += tuple(f"{side}_foot_joint" for side in LIMBS)

DT, DECIMATION = 0.005, 4
HOME = (0.0, 0.7, -1.4) * 4 + (0.0,) * 4
EFFORT = (32.0, 32.0, 45.0) * 4 + (8.0,) * 4
MAX_SPEED = (24.0, 24.0, 20.0) * 4 + (32.0,) * 4
KP, KD, KW = 75.0, 2.5, 0.5

UPPER, LOWER, RADIUS = 0.22, 0.24, 0.085
START_Z = RADIUS + UPPER * math.cos(HOME[1]) + LOWER * math.cos(HOME[1] + HOME[2])


def spawner():
    """Build a floating-base articulation on the active stage after Isaac Sim starts."""
    import isaaclab.sim as sim
    from pxr import Gf, UsdGeom, UsdPhysics

    white, yellow = (0.96, 0.95, 0.90), (1.0, 0.74, 0.02)

    @sim.clone
    def spawn(prim_path, cfg, translation=None, orientation=None):
        stage = sim.get_current_stage()
        root = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
        sim.standardize_xform_ops(root, translation=translation, orientation=orientation)

        def body(name, position, mass):
            path = f"{prim_path}/{name}"
            link = UsdGeom.Xform.Define(stage, path)
            link.AddTranslateOp().Set(Gf.Vec3d(*position))
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
            return path

        def collision(shape, color):
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])

        def cylinder(path, radius, width, color):
            shape = UsdGeom.Cylinder.Define(stage, path + "/shape")
            shape.CreateAxisAttr("Y")
            shape.CreateRadiusAttr(radius)
            shape.CreateHeightAttr(width)
            collision(shape, color)

        def segment(path, length):
            shape = UsdGeom.Capsule.Define(stage, path + "/shape")
            shape.CreateRadiusAttr(0.025)
            shape.CreateHeightAttr(length - 0.05)
            collision(shape, white)

        def hinge(parent, child, axis, anchor0, anchor1, limits=None):
            joint = UsdPhysics.RevoluteJoint.Define(stage, child + "_joint")
            joint.CreateBody0Rel().SetTargets([parent])
            joint.CreateBody1Rel().SetTargets([child])
            joint.CreateAxisAttr(axis)
            joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor0))
            joint.CreateLocalPos1Attr(Gf.Vec3f(*anchor1))
            if limits is not None:
                # USD revolute joint limits are in degrees. Policy targets use radians.
                joint.CreateLowerLimitAttr(limits[0])
                joint.CreateUpperLimitAttr(limits[1])
            UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular").CreateTypeAttr("force")

        base = body("base", (0, 0, 0), 9.0)
        box = UsdGeom.Cube.Define(stage, base + "/shape")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(0.50, 0.20, 0.14))
        collision(box, white)
        sim.define_articulation_root_properties(base, sim.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ))

        for side in LIMBS:
            x = 0.19 if side[0] == "F" else -0.19
            sign = 1 if side[1] == "L" else -1
            y = sign * 0.18
            hip = body(side + "_hip", (x, sign * 0.14, 0), 0.4)
            upper = body(side + "_thigh", (x, y, -UPPER / 2), 0.7)
            lower = body(side + "_calf", (x, y, -UPPER - LOWER / 2), 0.45)
            wheel = body(side + "_foot", (x, y, -UPPER - LOWER), 0.5)
            cylinder(hip, 0.045, 0.08, yellow)
            segment(upper, UPPER)
            segment(lower, LOWER)
            cylinder(wheel, RADIUS, 0.055, (0.05, 0.07, 0.09))
            hinge(base, hip, "X", (x, sign * 0.1, 0), (0, -sign * 0.04, 0), (-60, 60))
            hinge(hip, upper, "Y", (0, sign * 0.04, 0), (0, 0, UPPER / 2), (-85, 160))
            hinge(upper, lower, "Y", (0, 0, -UPPER / 2), (0, 0, LOWER / 2), (-155, -10))
            hinge(lower, wheel, "Y", (0, 0, -LOWER / 2), (0, 0, 0))
        return root

    return sim.RigidObjectSpawnerCfg(func=spawn, activate_contact_sensors=True)
