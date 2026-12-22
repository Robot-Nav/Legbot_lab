# SPDX-License-Identifier: Apache-2.0
"""Joint order and control units for the Go2W model already in the repository."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "resources" / "go2w_description"
SOURCE = ROOT / "urdf" / "go2w_description.urdf"
LIMBS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{side}_{part}_joint" for side in LIMBS for part in ("hip", "thigh", "calf"))
JOINTS += tuple(f"{side}_foot_joint" for side in LIMBS)
HOME = (0., .75, -1.5) * 4 + (0.,) * 4
LEG_SCALE = (.25, .5, .5) * 4
WHEEL_SCALE = 20.
KP, KD, KW = 80., 2., .6
DT, DECIMATION = .005, 4
TREAD = .40


def _wheel_bounds():
    # The visual and collision meshes in the public description share a local frame.
    root = ET.parse(ROOT / "dae" / "left_wheel.dae")
    positions = next(a for a in root.iterfind(".//{*}float_array") if "position" in a.get("id", "").lower())
    xyz = list(map(float, positions.text.split()))
    y = xyz[1::3]
    radius = max(math.hypot(x, z) for x, z in zip(xyz[::3], xyz[2::3]))
    return tuple(round(v, 3) for v in (radius, (max(y)-min(y))/2, (max(y)+min(y))/2))


RADIUS, HALF_WIDTH, OFFSET = _wheel_bounds()
_root = ET.parse(SOURCE)
_joints = {j.get("name"): j for j in _root.iterfind("joint")}
HALF_TRACK = OFFSET + sum(float(_joints[name].find("origin").get("xyz").split()[1]) for name in JOINTS[:2])
FRONT_AXLE = float(_joints[JOINTS[0]].find("origin").get("xyz").split()[0])
_limits = [_joints[name].find("limit") for name in JOINTS]
LOWER = tuple(float(e.get("lower", "-inf")) for e in _limits)
UPPER = tuple(float(e.get("upper", "inf")) for e in _limits)
EFFORT = tuple(float(e.get("effort")) for e in _limits)
MAX_SPEED = tuple(float(e.get("velocity")) for e in _limits)
START_Z = RADIUS + .006 + sum(
    -float(_joints[JOINTS[i]].find("origin").get("xyz").split()[2]) * math.cos(angle)
    for i, angle in ((2, HOME[1]), (12, HOME[1] + HOME[2]))
)


def urdf_text():
    """Build a collision-only simulation view in memory. Never edit the source asset."""
    root = ET.parse(SOURCE).getroot()
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        if link.get("name") not in {f"{side}_foot" for side in LIMBS}:
            continue
        collision = link.find("collision")
        origin = collision.find("origin")
        side = 1 if link.get("name")[1] == "L" else -1
        origin.set("xyz", f"0 {side * OFFSET} 0")
        origin.set("rpy", f"{math.pi / 2} 0 0")
        geometry = collision.find("geometry")
        geometry.clear()
        ET.SubElement(geometry, "cylinder", radius=str(RADIUS), length=str(2 * HALF_WIDTH))
    return ET.tostring(root, encoding="unicode")
