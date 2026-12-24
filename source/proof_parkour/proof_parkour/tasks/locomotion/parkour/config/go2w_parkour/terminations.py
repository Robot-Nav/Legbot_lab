"""Handle terrain exits as timeouts and base collisions as failures."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from locolab.tasks.manager_based.locomotion.velocity import mdp


@configclass
class ParkourTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.5})  # about 85 degrees

    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "out_of_bounds_distance": 4.0},
        time_out=True,
    )

    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            "threshold": 5.0,
        },
    )
