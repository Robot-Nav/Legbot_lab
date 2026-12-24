"""Delayed position targets for the legs and velocity targets for the wheels."""

from isaaclab.utils import configclass
from locolab.tasks.manager_based.locomotion.velocity import mdp
from locolab.tasks.manager_based.locomotion.velocity.mdp import symmetry
from locolab.tasks.manager_based.locomotion.velocity.mdp.actions.delayed_actions import DelayedAction
from locolab.utils.symmetry import MirrorTransform

from proof_parkour.assets.go2w import LEG_JOINTS, WHEEL_RADIUS, WHEEL_SPEED, WHEELS


class Go2WDelayedAction(DelayedAction):
    """Start a new delay queue at the default pose or zero wheel speed."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Cache the mapped zero command before any rollouts.
        self.process_actions(self.raw_actions)
        self._neutral_target = self.processed_actions.clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # DelayedAction seeds history from the processed values. JointAction
        # only clears the raw values, so replace stale targets before it runs.
        self.processed_actions[ids] = self._neutral_target[ids]
        super().reset(env_ids)


@configclass
class Go2WActionsCfg:
    """Twelve leg position offsets followed by four wheel speeds in rad/s."""

    joint_pos = mdp.DelayedActionCfg(
        class_type=Go2WDelayedAction,
        action=mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=LEG_JOINTS,
            scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
            use_default_offset=True,
            clip={".*": (-10.0, 10.0)},
            preserve_order=True,
            symmetry_transform=symmetry.joint_action,
        ),
        delay_range=(0, 1),
    )
    wheel_vel = mdp.DelayedActionCfg(
        class_type=Go2WDelayedAction,
        action=mdp.JointVelocityActionCfg(
            asset_name="robot",
            joint_names=WHEELS,
            preserve_order=True,
            scale=1.0 / WHEEL_RADIUS,  # Unit action corresponds to 1 m/s at the wheel rim.
            clip={".*": (-WHEEL_SPEED, WHEEL_SPEED)},
            symmetry_transform=symmetry.joint_action,
        ),
        delay_range=(0, 1),
    )


def mirror_last_action(*, env, **_):
    """Compose the two action permutations in action-manager order."""
    indices, signs = [], []
    for name in env.action_manager.active_terms:
        transform = symmetry.joint_action(term=env.action_manager.get_term(name))
        offset = len(indices)
        indices.extend(offset + i for i in transform.index)
        signs.extend(transform.sign)
    return MirrorTransform.from_sequences(indices, signs)
