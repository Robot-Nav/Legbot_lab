# SPDX-License-Identifier: Apache-2.0
"""Headless vector adapter for Go2W on level ground, a signed step or stairs."""
import mujoco as mj
import numpy as np
import torch

from .robot import DECIMATION, DT, EFFORT, HOME, JOINTS, KD, KP, KW, START_Z, TREAD, urdf_text


TERRAIN = (("floor", 32.), ("step", 16.), ("first_tread", TREAD / 2), ("second_tread", TREAD / 2))


def _model():
    spec = mj.MjSpec.from_string(urdf_text())
    spec.compiler.fusestatic = True
    # Fixed collision-only calf links carry no additional mass in the URDF.
    spec.compiler.inertiafromgeom = mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.body("base").add_freejoint()
    spec.option.timestep = DT
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    for i, (name, effort) in enumerate(zip(JOINTS, EFFORT, strict=True)):
        actuator = spec.add_actuator(target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                                     forcelimited=True, forcerange=(-effort, effort))
        if i < 12:
            actuator.set_to_position(KP, KD)
        else:
            actuator.set_to_velocity(KW)

    # Kinematic boxes allow different step poses in each MjData. Terrain
    # priority lets friction decrease below the robot's default coefficient.
    for name, half_length in TERRAIN:
        body = spec.worldbody.add_body(name=name, mocap=True)
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=(half_length, 16., 1.),
                      mass=0., priority=1, solref=(.012, 1.))
    return spec.compile()


class Physics:
    """One shared CPU model, with independent integration state per environment."""

    def __init__(self, num_envs, device):
        self.device = device
        m = self.model = _model()
        self.weight = float(m.body_mass.sum() * -m.opt.gravity[2])
        self.data = [mj.MjData(m) for _ in range(num_envs)]
        self.friction = np.ones(num_envs)
        self.terrain = [m.geom(name).id for name, _ in TERRAIN]
        self.base = m.body("base").id
        joints = [m.joint(n).id for n in JOINTS]
        self.q_index = m.jnt_qposadr[joints]
        self.v_index = m.jnt_dofadr[joints]
        bodies = m.jnt_bodyid[joints]
        self.legs, self.wheels = bodies[:12], bodies[12:]
        self.offsets = m.geom_pos[m.body_geomadr[self.wheels]]
        self.pairs = np.zeros((m.nbody, m.nbody), dtype=np.int8)
        for side in (0, 1):
            front, rear = self.wheels[side], self.wheels[side + 2]
            self.pairs[front, rear] = side + 1
            self.pairs[rear, front] = -(side + 1)

        shapes = dict(pos=(3,), gravity=(3,), velocity=(3,), omega=(3,), q=(16,), dq=(16,),
                      torque=(16,), wheel=(4, 3), force=(DECIMATION, 4, 3),
                      leg_force=(DECIMATION,), pair_force=(DECIMATION,), base_force=(DECIMATION,))
        self.buffers = {k: np.zeros((num_envs, *shape), np.float32) for k, shape in shapes.items()}

    def reset(self, ids, heights, distances, friction, stairs):
        """Start at elevation zero. Stair heights are negative and per riser."""
        m = self.model
        rows = zip(ids.tolist(), heights.tolist(), distances.tolist(), friction.tolist(), stairs.tolist(), strict=True)
        for idx, h, distance, mu, descending in rows:
            d = self.data[idx]
            mj.mj_resetData(m, d)
            # The lower floor continues beneath every riser. A single surface
            # avoids a spurious edge in flat driving and at the final landing.
            d.mocap_pos[:] = (0., 0., -4.)
            d.mocap_pos[0] = (0., 0., (3 * h if descending else min(0., h)) - 1.)
            if h != 0.:
                d.mocap_pos[1] = (np.copysign(16., h), 0., max(0., h) - 1.)
            if descending:
                d.mocap_pos[2] = (.5 * TREAD, 0., h - 1.)
                d.mocap_pos[3] = (1.5 * TREAD, 0., 2 * h - 1.)
            d.qpos[:3] = (-distance, 0., START_Z)
            d.qpos[self.q_index] = HOME
            self.friction[idx] = mu
            for samples in self.buffers.values():
                samples[idx].fill(0.)
            self._pose(idx, d)

    def _pose(self, idx, d):
        # mj_step leaves cached transforms at the beginning of the last substep.
        mj.mj_kinematics(self.model, d)
        rotation = d.xmat[self.base].reshape(3, 3)
        out = self.buffers
        out["pos"][idx] = d.xpos[self.base]
        out["gravity"][idx] = -rotation[2]
        out["velocity"][idx] = d.qvel[:3] @ rotation
        out["omega"][idx] = d.qvel[3:6]
        out["q"][idx] = d.qpos[self.q_index]
        out["dq"][idx] = d.qvel[self.v_index]
        wheel_rot = d.xmat[self.wheels].reshape(4, 3, 3)
        out["wheel"][idx] = d.xpos[self.wheels] + np.einsum("nij,nj->ni", wheel_rot, self.offsets)

    def _contacts(self, idx, substep, d):
        m = self.model
        mj.mj_rnePostConstraint(m, d)
        # Net world-frame contact force includes all shapes on each welded body.
        forces = d.cfrc_ext[:, 3:]
        out = self.buffers
        out["force"][idx, substep] = forces[self.wheels]
        out["leg_force"][idx, substep] = np.linalg.norm(forces[self.legs], axis=1).max()
        out["base_force"][idx, substep] = np.linalg.norm(forces[self.base])

        # Isolate wheel-to-wheel impacts from simultaneous ground support.
        a, b = m.geom_bodyid[d.contact.geom].T
        side = self.pairs[a, b]
        peak = 0.
        if side.any():
            totals = np.zeros((2, 3))
            local = np.empty(6)
            for j in np.flatnonzero(side):
                mj.mj_contactForce(m, d, j, local)
                world = local[:3] @ d.contact[j].frame.reshape(3, 3)
                totals[abs(side[j]) - 1] += np.sign(side[j]) * world
            peak = np.linalg.norm(totals, axis=1).max()
        out["pair_force"][idx, substep] = peak

    def step(self, targets):
        """Apply joint position and forward wheel rate targets through bounded PD servos."""
        m = self.model
        commands = targets.detach().cpu().numpy()
        for idx, d in enumerate(self.data):
            m.geom_friction[self.terrain, 0] = self.friction[idx]
            d.ctrl[:] = commands[idx]
            for substep in reversed(range(DECIMATION)):
                mj.mj_step(m, d)
                self._contacts(idx, substep, d)
            self.buffers["torque"][idx] = d.actuator_force
            self._pose(idx, d)

    def state(self):
        # Copy even on CPU so a subsequent partial reset cannot mutate a rollout.
        return {k: torch.tensor(v, device=self.device) for k, v in self.buffers.items()}

    def close(self):
        self.data.clear()
        self.model = None
